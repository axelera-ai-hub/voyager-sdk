---
title: "Profiling Pipeline Builder pipelines"
---
# Profiling Pipeline Builder pipelines

Start with the built-in profiler: it reports where each operator's time goes and
whether the host or the device limits throughput. When a row is blocked and you need
the Python frame behind it, use [py-spy](#external-py-spy). To see when each call ran,
on which thread, and how long the device sat idle, record a timeline with Tracy, as
[Read a pipeline on a Tracy timeline](tracy-timeline.md) shows.

## Quick start

The whole report, for a model you already have. Either front door prints the
same report, because both call the same measurement path:

```bash
axzoo benchmark yolov8n_coco --video clip.mp4 --in-flight 4
python yolov8n_coco_axrelay.py --benchmark clip.mp4   # a generated model recipe
```

`axzoo benchmark` adds a header line per chain (the standard pipeline, then each
variant the recipe declares) and takes `--in-flight`. The recipe has no such option
and streams at the runtime's default in-flight window.

To profile a pipeline you built yourself, wrap the run in an `OperatorProfiler`
and read `summary()`:

```python
from axelera.runtime import op, profiler

pipeline = op.seq(op.letterbox(640, 640), op.to_tensor(), op.load('yolov8n-coco.axm'))

prof = profiler.OperatorProfiler()
with prof:
    for image, result in pipeline.stream('clip.mp4', max_in_flight=4):
        pass

for name, m in prof.summary().items():
    print(f"{name:40} {m['mean_ms']:7.2f} ms  {m['faults_mean']:6.0f} faults  "
          f"{m['count']:5} calls")
```

Import the submodules off `axelera.runtime` as above. `axelera.runtime.profiler`
is the name a page or a traceback shows, but it is installed as an attribute of
the package rather than as an importable path, so
`from axelera.runtime.profiler import OperatorProfiler` raises
`ModuleNotFoundError`. The same is true of `bench`.

`summary()` returns one row per operator, keyed by `model/operator` (a stage such
as `source_pull` has no model, so it keys as a bare name), sorted most expensive
first. Nothing is recorded outside the `with` block. A run with no profiler active
pays one flag test per operator, about 77 ns; none of the clocks, the fault probe
or the record append run.

For what each column of `summary()` means field by field, see the
[Profiler reference](../../reference/pipeline-builder/api/axelera.runtime.profiler.md); this page is about
reading the report those fields produce.

To render the same rollup the benchmark prints rather than your own loop, use
`bench.benchmark_pipeline(pipeline, 'clip.mp4')` and pass its `BenchmarkResult`
to `bench.format_benchmark`. That path raises `bench.BenchmarkRefused` if DEBUG
logging would invalidate the numbers, so catch it and print the reason.

## The report

One real run: `yolov8n-coco` over the first 200 frames of a 480p H.264 clip, on one
Metis device (4 AIPU cores) on a host with 128 CPU cores. The command was
`axzoo benchmark yolov8n-coco --video clip.mp4 --in-flight 4 --frames 200 --device metis-0-c2-0`;
the chain header that `axzoo benchmark` prints first is left out:

```
Latency e2e (ms, N=1000, serial):
  min 10.00  mean 11.18  p50 11.20  p95 11.38  p99 11.46  p99.9 13.76  max 14.61  stddev 0.21  jitter 4.60
Per-operator/stage time (ms, streamed at in_flight=4), execution order within each model.
  Mean/CPU/Queue/Submit/GPU/Copy/Faults are per CALL: a cascade body runs once per detection, so read Count beside them.
    Name                                   Mean      CPU    Queue   Submit      GPU     Copy   Faults      Min      Max   Count  Flag
  yolov8n-coco                        1828.47 ms total (57.2% of profiled)
    AxRuntimeModel                         9.11     0.85        -        -        -        -        1     7.01    19.27     200  DEVICE WAIT
    _ListUnpack                            0.03     0.03        -        -        -        -        0     0.02     0.16     200
  pipeline                            1370.91 ms total (42.8% of profiled)
    source_pull                            0.19     0.16        -        -        -        -        0     0.06     4.71     200  STAGE
    ResizeClOperator                       3.77     1.98        -        -        -     1.30        1     1.75    11.59     200  OUTPUT COPIED
    UltralyticsYoloDecode                  1.68     0.81        -        -        -        -        1     0.62     5.91     200
    Nms                                    0.67     0.24        -        -        -        -        0     0.16     5.19     200  BLOCKED
    ToImageSpace                           0.38     0.38        -        -        -        -        0     0.31     0.49     200
    AxDetection                            0.17     0.17        -        -        -        -        0     0.14     0.25     200
Host/device wall-time share (streamed at in_flight=4; device = compute + data transfer; per-frame averages, not one frame's latency decomposition):
  device (inference)  9.11 ms/frame  (57.0% of summed wall)
  host   (pre/post)   6.69 ms/frame  (41.8% of summed wall)
  pull   (decode wait)    0.19 ms/frame  (1.2% of summed wall)
  device_ms is a per-frame average, not a throughput; see occupancy below.
Throughput (wall-clock, streamed pipeline):
  200 frames in 0.83 s  ->  240.7 fps  (in_flight=4)
  host cpu 274.3% (=2.74 cores)  peak mem 360.7 MB
Decode: software
Source queue depth (decode buffer occupancy):
  mean 29.4  min 0  max 30
Occupancy (at the declared concurrency; answers where the throughput above goes):
  device occupancy   49.4%  (of 4 device cores)
  host cores used    2.74 of 128 available
  in-flight depth    3.4 achieved  (in-flight window 4)
Device throughput (wall-clock, streamed chip op only; excludes pre/post + pack):
  4438 frames in 10.00 s  ->  443.7 fps  (in_flight=4)
  this is the fps counterpart to device_ms above; the two are latency vs throughput, not a contradiction.
Boundary (per frame; data counted at the device dtype):
  input  0  1.68 MB moved for 1.23 MB of data (1.4x): (1, 3, 640, 640) -> (1, 642, 656, 4) int8
  output 0  0.41 MB moved for 0.41 MB of data (1.0x): (1, 64, 80, 80) -> (1, 80, 80, 64) int8
  output 1  0.10 MB moved for 0.10 MB of data (1.0x): (1, 64, 40, 40) -> (1, 40, 40, 64) int8
  output 2  0.03 MB moved for 0.03 MB of data (1.0x): (1, 64, 20, 20) -> (1, 20, 20, 64) int8
  output 3  0.82 MB moved for 0.51 MB of data (1.6x): (1, 80, 80, 80) -> (1, 80, 80, 128) int8
  output 4  0.20 MB moved for 0.13 MB of data (1.6x): (1, 80, 40, 40) -> (1, 40, 40, 128) int8
  output 5  0.05 MB moved for 0.03 MB of data (1.6x): (1, 80, 20, 20) -> (1, 20, 20, 128) int8
```

Four rows to read together. `AxRuntimeModel` is flagged `DEVICE WAIT`: wall 9.11
against cpu 0.85, because it waits on the chip, which is what it is for. It is
also the largest cost in the run, 57.2% of the profiled time. `ResizeClOperator`
comes next at 3.77 ms against 1.98 ms of CPU, and is flagged `OUTPUT COPIED`: its
result had to be copied into the operator's buffer, and `Copy` puts that at
1.30 ms a call (see [GPU timings](#gpu-timings-what-the-kernel-did)). `Nms` reads
`BLOCKED`, wall 0.67 against cpu 0.24, so it spends most of its call off-CPU,
but at 0.67 ms it is not where this pipeline's time goes. And `source_pull` reads
wall 0.19 against cpu 0.16 with 0 faults: it is the queue pop, not decode (see
below). `GPU`, `Queue` and `Submit` read `-` because this run did not ask for GPU
timings. Every Count is 200, one call per frame of the capped run.

The occupancy block cross-checks against the rows above it. It takes its fps from
the profiled pass, which ran at about 217 fps here (the report does not print it;
the 240.7 under `Throughput` is a separate streamed pass): 49.4% of 4 cores is
about 1.98 cores busy, which is `fps x device_ms` = 217 x 9.11 ms; and the depth
is `fps x (device_ms + host_ms)` = 217 x 15.80 ms = 3.4 of the 4 requested.
Neither side is saturated: about half the device's cores are busy and the host
uses 2.74 of its 128 cores. The source queue is nearly full (mean 29.4 of 30), so
decode keeps up. What is left is the window itself: 4 frames in flight, each
resident for about 16 ms, cannot pass much more than 253 fps, so a wider
`--in-flight` is the next run to try.

## What a refused run looks like

Per-frame DEBUG logging on the device path measurably slows a run (see
`profiler.debug_logging_warning()`), so a timed run refuses to report while it is active
rather than printing a number that is quietly about 33% low:

```
Error: DEBUG logging is enabled (axelera.runtime2); per-frame DEBUG logging costs
roughly 33% of throughput on the device path (measured 220.7 fps with it vs 331.8
fps without, same command otherwise), which would invalidate a timed report.
Rerun without -v/DEBUG logging.
```

`axzoo benchmark` checks this before it opens the device or loads the `.axm`, and
a standalone recipe checks it before the build, so the refusal costs you no
compile. Rerun without `-v`.

## How to read the report

Work through these in order. Each answers a narrower question than the last,
and an earlier "no" makes the later ones moot.

1. **Is the run trustworthy?** If it refused to report because per-frame
   DEBUG logging was active, fix that and rerun; nothing below is worth
   reading from a run that never happened.

2. **Where is the wall time?** The `Per-operator/stage time` table is one
   block per model, most expensive model first, so a cascade does not read as
   one flat list in which two models' rows interleave. Within a model the rows
   are in execution order, which is what makes a fusion that did not fire
   legible: its `NchwToNhwc`, `Quant` and `Pad` stay adjacent where the
   optimized pipeline shows a single `QuantizeTransposePad`. Rows the pipeline
   runs outside any model, decode included, group under `pipeline`.
   `source_pull` is the frame pull timed on the streaming pass, not an
   `Operator`; it and any other row flagged `STAGE` are not operators. It times
   the PULL, not decode: a `VideoSource` decodes on its own thread into a
   bounded queue, so this row's cpu and faults are the queue pop's and read
   near zero however hard decode is working. Decode shows up instead as this
   row's wall-minus-cpu (waiting on an empty queue) and in `Source queue
   depth`. Rank models by the
   group header, never by scanning the `Mean` column: those are per call, and
   a cascade breaks the two apart (see Cascades below).

3. **For an expensive row, is it computing or waiting?** Compare `Mean`
   (wall) against `CPU`. When they track together, the row is doing real
   compute and the fix is a faster kernel. When wall pulls away from a flat
   `CPU`, the thread spent that time off-CPU (a lock, the GIL, or a device
   wait), and the fix is concurrency or contention, not a faster kernel. The
   device op is flagged `DEVICE WAIT` rather than `BLOCKED`/`STRONGLY
   BLOCKED`: it waits on the chip by design, so that classification would
   otherwise fire on every run and tell you nothing.

   For a row that runs a GPU kernel, wall and cpu cannot answer this at
   all: both are clocks on the calling thread, and that thread submits the
   kernel and waits. `GPU` is the answer, and on OpenCL it is a `-` until you
   ask for it (see [GPU timings](#gpu-timings-what-the-kernel-did)).

4. **Is an expensive row allocating?** `Faults` is minor page faults per
   call: the kernel supplying and zeroing fresh pages, which is what memory
   allocation costs and what neither time column can separate from
   arithmetic. A row that allocates a large output every frame reads in the
   hundreds; one that reuses a buffer it already owns reads 0. So a large
   `Mean` with a `CPU` that tracks it and a fault count in the hundreds is an
   allocation cost, and the fix is to reuse the output buffer rather than to
   speed up the kernel. The column is a constant 0 wherever the probe cannot
   run: Windows has no `resource` module, and macOS and the BSDs have one
   without `RUSAGE_THREAD`. On those a 0 means "not measured", not "took no
   pages", so read the column only on Linux.

   A 0 means the call did not have to take pages from the kernel, which is not
   quite "did not allocate": an allocation served from a cached arena is free,
   and reads as free. glibc raises its mmap threshold when it sees repeated
   large frees, up to a 32 MiB ceiling, so a repeated allocation below that
   size can fault on its first few calls and then settle at 0, while one above
   it is a fresh mapping every call and keeps costing. Measured on a repeated
   16 MiB allocation the counts go 520, 507, 0, 0, 0; at 32 MiB and above they
   stay at 528 every round. Either way the column is reporting what the call
   actually paid.

5. **Which resource is the constraint?** `Occupancy` reports device
   occupancy (percentage of the DEVICE's own cores actually kept busy, never
   of the `--in-flight` window, which is a knob and not a capacity) next to
   host cores used against available. High device occupancy
   with host cores to spare points at the device; the reverse points at the
   host; both near their ceiling means neither alone explains the throughput.

6. **If neither is saturated, who is starving whom?** Still in `Occupancy`,
   compare the achieved in-flight depth against the requested `--in-flight`;
   well below it means something other than the declared concurrency window
   is limiting throughput. Then check `Source queue depth`: mostly empty
   means the pipeline is source-starved (decode cannot keep up); mostly full
   means it is back-pressured onto decode; low and cores sitting idle points
   at the submission loop itself rather than decode or the device. The
   `pull (decode wait)` line of `Host/device wall-time share` is that wait in
   ms per frame, kept out of the host figure so a decode change does not read
   as a preprocess change, and the `Decode:` line above the queue depth names
   the decode path that ran.

7. **What you must not compare across sections.** `device_ms` (in
   `Per-operator/stage time` and `Host/device wall-time share`) is a latency
   in ms per frame at the declared concurrency; device throughput (the
   `Device throughput` section) is an fps. The two only reciprocate
   (`1000/device_ms == fps`) at `--in-flight 1`; at higher concurrency, read
   `Occupancy` instead of dividing one into the other. `Host/device
   wall-time share` is itself a per-frame average of wall time summed across
   concurrently running workers, not a decomposition of one frame's latency,
   so it will not add up to (or otherwise reconcile with) the single-stream
   `Latency e2e` block above it.

8. **What crosses between host and chip, and which build setting changes it?**
   `Boundary` lists, per frame, every tensor the device model reads and writes and
   every host constant copied into a device input: the bytes moved against the data
   they hold (counted at the device dtype), and the host and device shapes. A packed
   3-channel 640x640 image, for example, reads
   `1.68 MB moved for 1.23 MB of data (1.4x)`. A model output that reads a device
   tensor another output already read moves nothing more, and its row says so. A
   tensor the plan states no host shape for shows its bytes and says its data is
   unknown. Each model's bytes count every call it made in the profiled pass, over
   the frames that pass ran: a model run once per tile or per detection reads, say,
   `5.00 calls a frame`, and a model behind a gate that runs every third frame
   `0.33 calls a frame`. In a cascade every row starts with the model it belongs to.
   `--json` carries the same figure as `calls_per_frame` on each `boundary` entry,
   beside the bytes of one call. Where several models are recorded under one profile
   row (the same name in the same place), the row cannot tell their calls apart: their
   rows give the bytes of one call and say `shared by 2 models, calls a frame unknown`,
   and `calls_per_frame` is null. Name the models apart to count them. If the record of
   a model could not be built, the section says so and why, and its `--json` entry
   carries the reason as `error`. The host time spent converting these tensors is in
   the per-operator table above.

   Below the rows, a line says more where a build setting is involved:

   | What the line says | What it costs | What to do |
   |---|---|---|
   | The image input's channels cross padded to the device lanes, and the build turned `enable_swicr` off | Every padded byte is converted on the host, copied over PCIe and read by the device: a 3-channel 640x640 image padded to 64 lanes moves about 26 MB a frame for 1.2 MB of data | Build with `enable_swicr` on, its default: the compiler then packs a few-channel input when the model's first convolution allows it. |
   | The image input's channels cross padded, and the build has `enable_swicr` on | The same | Nothing in the build: the compiler did not pack this model's first convolution, and no build setting changes that. A newer compiler may pack it. |
   | The image input's channels cross padded, and the line names no setting | The same | The build does not record its swICR setting, so the report cannot say which of the two above applies. |
   | Device outputs that cross as float32 | 4x the bytes of int8, and the fused postamble kernels the SDK ships today read int8 only | On a model quantized with `AxeleraQuantizerConfig` (the default is float32), `device_output_dtype='int8'` makes the device send int8 for the host to dequantize. It takes a rebuild, which the compiler refuses if a device output does not end on an int8 grid. Keep float32 where the host side of the model needs it, or where int8 loses accuracy. |

   An input the compiler packed (its pixels folded into the lanes) gets no line, even
   when a small image crosses at more than twice its data. An output head with few
   channels (box coordinates, for example) is padded to the lanes too, about 16x its
   data, but no setting changes that, so its row has no line.

## GPU timings: what the kernel did

The GPU here is the graphics device the preprocess runs on, through OpenCL or
Vulkan compute, not the AIPU.
Everywhere else in this report "device" means the AIPU (`device_ms`, `DEVICE
WAIT`, `Device throughput`); this one column is about the other chip.

Every other column in the report is a clock on the thread that called the
operator. For a GPU operator that is the wrong thread: it hands a kernel to the
driver and waits, so its wall time says how long the wait was and nothing about
how much of it the GPU spent working. The `GPU` column is the GPU's own answer,
read off timestamps the GPU writes around the kernel.

An operator running on Vulkan compute (`vulkan=True`) fills it in every
profiled run, with nothing to switch on: it writes those timestamps only on a
profiled call, around its own kernel.

On OpenCL it is off by default. Asking the driver to stamp commands is a
property of the OpenCL command queue, set when the queue is created, and it
applies to every command on it: a contended resize takes 0.39 ms longer per call
under it, about a quarter. So a run with it on measures the kernel honestly but
is not the pipeline you ship, and the throughput it reports is not a release
number.

Ask for it per run, and compare the fps against the same run without it before
you trust either:

```python
result = bench.benchmark_pipeline(pipeline, 'clip.mp4', gpu_timing=True)
print(bench.format_benchmark(result))
```

Every row that ran a GPU kernel then carries a `GPU` figure beside its `Mean`:
`ResizeClOperator` in the report above, and `op.resize`, `op.letterbox`,
`op.color_convert`, `op.perspective`, `op.barrel_correct` and `op.polar` in a
pipeline that uses them. A row whose `GPU` is a small fraction of its `Mean`
will not get faster from a faster kernel, which is the reading no other column
in this report can give.

Three more columns split the rest of that call. `Queue` is the command waiting
in the host queue and `Submit` the command handed to the GPU but not yet
running, both on the GPU's own clock; waiting behind other threads' kernels
lands in one or the other depending on the driver, so read them together. They
are OpenCL's stamps, and a Vulkan row reads `-` in both. `Copy` is what copying
the output into the operator's buffer cost on the calls that had to (see
`OUTPUT COPIED` below), and reads `-` on a row whose output was written in
place. What is left of `Mean` after those four is the operator's own host work
and its wait for the GPU to report back. A Radeon iGPU, ROCm OpenCL, each
operator on a 720p frame:

```
    Name                                   Mean      CPU    Queue   Submit      GPU     Copy   Faults      Min      Max   Count  Flag
    Polar                                  0.47     0.06     0.01     0.01     0.38        -        0     0.44     0.52      50  BLOCKED
    ResizeClOperator                       0.25     0.08     0.01     0.01     0.15        -        0     0.23     0.35      50  BLOCKED
```

`Polar` spends 0.38 of its 0.47 ms in the kernel, so a faster kernel is what
would speed it up. Its queue and submit times are 0.01 ms each, and nothing was
copied, which leaves about 0.07 ms of host work, close to its `CPU` time.

`axzoo benchmark` does not arm OpenCL, so an OpenCL row reads `-` in the report
above and in anything else that calls `benchmark_pipeline` without the flag. That is
deliberate: the numbers those commands print are meant to be release numbers.
Each OpenCL operator keeps the queue of the scheduler current at its first
call, so a pipeline stays armed, or unarmed, for as long as it lives. Its last
warmup call tells `benchmark_pipeline` which: a pipeline that already ran armed
makes a later run without `gpu_timing=True` refuse rather than print the fps
of the measured pipeline as a release number, and one that already ran unarmed
makes a `gpu_timing=True` run refuse rather than print `-` in every OpenCL row.
Build a pipeline for each kind of run, each under a scheduler in that state.

For a pipeline you built yourself on OpenCL, arm the scheduler instead. It has
to happen before the first run, because that is what creates the queue:

```python
from axelera.runtime import scheduler
scheduler.current().cl_profiling = True     # raises if an unarmed queue already exists
```

Then each record carries a `GpuTiming` (`profiler.ProfileRecord.gpu`) with
`exec_ns` (the kernel itself), and on OpenCL also `queue_ns` (the command
waiting in the host queue) and `submit_ns` (the command submitted but not yet
running). Waiting behind other threads' commands on the shared queue lands in
`queue_ns` or in `submit_ns`, depending on the driver, so read the two together.
Vulkan has nothing standing for those two, so a Vulkan record leaves them `None`.
A call whose output had to be copied also carries `copy_ns`: on OpenCL the map
that brought the result back, timed by its own stamps, plus the host copy into
the operator's buffer; on Vulkan the host copy back after the dispatch.

Two things are worth knowing about how absence is reported, because a zero here
would be a lie:

- A row with `-` in `GPU` runs no GPU kernel at all (true of most rows), or runs one
  on an OpenCL queue nobody armed. `summary()` leaves the key out in both cases
  rather than reporting `0.00`. `Queue` and `Submit` follow the same rule.
  `Copy` usually does too, but a driver that stamps the copy on an unarmed
  queue fills it in, as the `ResizeClOperator` row in the report above shows.
- An `OUTPUT COPIED` flag needs no arming. Its cost is the `Copy` column, which
  on OpenCL usually does. The flag says the operator's result had to be copied into its
  output: on OpenCL the driver declined the zero-copy import of that output, on
  Vulkan the device could not import its memory. It is a silent assumption
  failure (the pipeline runs and returns the right pixels), and it is the thing
  most likely to differ between platforms, so it is worth checking on any host
  you have not measured before. An operator that writes a dma_buf output, such
  as the model input on a host that imports one, writes it in place and is never
  flagged.

## Cascades: read Count, not just Mean

A cascade ([`op.for_each` over a detector's output](cascade-tutorial.md)) runs its body once per
detection, so within one report some rows have a Count several times the frame
count while the models around them have one. Reading down the Mean column then
gets the answer backwards. Five frames, twenty detections each:

```
    Name                                   Mean      CPU    Queue   Submit      GPU     Copy   Faults      Min      Max   Count  Flag
  cascade/ages/age_gender               55.39 ms total (77.5% of profiled)
    crop                                   0.05     0.05        -        -        -        -        0     0.05     0.12     100
    cls_infer                              0.50     0.50        -        -        -        -        0     0.50     0.50     100
  cascade/yolov8n_coco                  16.04 ms total (22.5% of profiled)
    det_preproc                            1.20     1.20        -        -        -        -        0     1.20     1.21       5
    det_infer                              2.00     2.00        -        -        -        -        0     2.00     2.00       5
```

`det_infer` has the largest Mean in the report, 2.00 ms, four times `cls_infer`'s
0.50 ms. It is also the cheaper of the two: it runs once per frame where
`cls_infer` runs twenty times, so it costs 10 ms of the run against the
classifier's 50 ms. Optimizing the row with the biggest Mean would be work spent
on 22.5% of the frame.

The group totals get this right (77.5% against 22.5%) because a total is over the
whole run and so already carries the call count. So rank models by the group
header, and use the per-row columns only to ask why one row inside a model is
expensive. For a row's per-frame cost, divide its total by the frame count the
`Throughput` section prints.

Scope comes from the containers that ran the operator, so a cascade body is
attributed to its own model rather than merged into its parent
(`cascade/ages/age_gender/cls_infer`). Name your models: an unnamed `op.load(...)`
falls back to the stem of its `.axm`, and two unnamed models sharing a basename
merge into one row.

## A running app: attach, a window, lock time

An app that runs for hours can profile without restarting its stream. Attach a
profiler to the scheduler that runs the frames and read it from any thread:

```python
from axelera.runtime import profiler, scheduler

prof = profiler.OperatorProfiler(gil=True, window_seconds=10)
scheduler.current().attach_profiler(prof)

# later, from any thread
for row in prof.rows():
    print(f"{row.qualified_name:40} {row.mean_ms:7.2f} ms  {row.gil_mean_ms:7.2f} ms locked")

scheduler.current().detach_profiler()
```

- `attach_profiler` takes effect from the next frame, source pull included, of
  every `stream`, `batch` and multistream run on that scheduler. A profiler
  enabled with `with prof:` on the driving thread keeps recording those frames
  too: each record goes to both. Work a frame hands to the scheduler, such as the
  tiles a tiling operator spreads with `batch`, is recorded by the profilers that
  frame started with. A pipeline called directly, a bare tiling operator
  included, does not go through the scheduler and is not profiled by it. A second
  attach, or a detach with nothing attached, raises.
- `disable()` ends a profiler on every thread it was enabled on; an attachment
  lasts until `detach_profiler()`.
- A profiler enabled on a thread where another is in scope, such as a nested
  `with inner:` inside `with prof:`, takes its place there until it ends; `prof`
  then records again.
- `window_seconds` keeps only the records of the last that many seconds, so a
  long run's memory stays bounded and the rows describe recent frames.
- `rows()` returns typed `ProfileRow`s, most expensive first; `summary()` is the
  same data as plain dicts (`ProfileRow.as_record()`). Both are a snapshot of the
  records taken under the profiler's lock when they are called.
- `gil=True` adds `gil_total_ms` and `gil_mean_ms`: the time the operator's thread
  held the interpreter lock. A native thread samples the lock about every 100 us,
  so read it as a mean over many calls. A row with high `gil_mean_ms` and low
  `cpu_mean_ms` is a native call that keeps the lock while it waits, which stalls
  every other Python thread in the process. Without `gil=True` the `gil_*` fields
  are `None`. `gil=True` raises at `enable()` or attach on an interpreter that
  runs without the lock.

## External: py-spy

The built-in profiler answers *where* time goes and *whether* the device or
host is the bottleneck, but not *which Python frame* is holding the GIL when
a row shows up `BLOCKED`. For that, reach for
[py-spy](https://github.com/benfred/py-spy) instead of adding a profiling
dependency to the runtime. It is not vendored here and should not become one:
it is used occasionally, and a sampling profiler with a flame-graph output
needs a human to read it, not an API to call.

Two gotchas that will otherwise cost you the whole session:

1. **Attaching to a running process fails under the default `ptrace_scope=1`.**
   Spawn the target as py-spy's own child instead of attaching after the fact:

   ```bash
   py-spy record -o profile.svg -- python3 my_pipeline.py video.mp4
   ```

   Attaching to an already-running pid (`py-spy record -o profile.svg --pid <pid>`)
   needs either root or a relaxed `ptrace_scope`; spawning as a child sidesteps
   the permission check entirely.

2. **Pin the interpreter by absolute path, or py-spy profiles the wrong
   install.** `py-spy record -- python3 ...` resolves `python3` from `PATH` at
   spawn time, which is whichever environment happens to be active in that
   shell. If you have more than one, that is not necessarily the one holding
   the pipeline you meant to profile. Name the interpreter outright:

   ```bash
   py-spy record -o profile.svg -- /path/to/venv/bin/python my_pipeline.py
   ```

   `python -c "import sys; print(sys.executable)"` in the environment you want
   prints the path to use. Confirm it before reading the flame graph: a
   silently-wrong `python3` profiles a different install and reports no error
   saying so.
