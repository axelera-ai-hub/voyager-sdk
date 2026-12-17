---
title: "Read a Pipeline on a Tracy Timeline"
---
# Read a pipeline on a Tracy timeline

This tutorial runs one YOLOv8n detection pipeline four ways and records each run
with [Tracy](https://github.com/wolfpld/tracy), a timeline profiler. A capture shows
every operator call as a bar on the thread that ran it, so you can see which work the
runtime removed, which work it moved to other threads, and how long the device sat idle.

These are the four runs, measured on one Metis device (four AIPU cores) with a
480p H.264 video, 300 frames each:

| Step | How the pipeline runs | Time per frame | Device busy | Device calls open |
|---|---|---|---|---|
| 1 | `pipeline(image)` in a Python loop | 23.50 ms | 23.0% | 0.23 |
| 2 | `pipeline.stream(source, max_in_flight=4)` | 6.98 ms | 42.9% | 0.84 |
| 3 | `pipeline.optimized()` in a Python loop | 11.49 ms | 64.5% | 0.65 |
| 4 | optimized, `stream(source, max_in_flight=4)` | 4.06 ms | 94.4% | 1.87 |

"Device busy" is the share of the run during which at least one frame was on the
device. "Device calls open" is how many frames were on the device at the same time,
on average. [Measure the device share](#measure-the-device-share) shows how both are
computed from a capture. Over three runs of each step, the time per frame stayed within
22.69 to 23.50 ms (step 1), 6.28 to 6.98 ms (step 2), 10.20 to 11.49 ms (step 3) and
4.06 to 4.16 ms (step 4). Three runs with a runtime without Tracy gave 22.20 to 23.21,
6.77 to 8.10, 10.37 to 11.30 and 3.65 to 3.91 ms. Steps 1 to 3 overlap the ranges
above; step 4 ran 5 to 10% faster without a capture, so read a captured step 4 as a
slight overestimate. Your numbers depend on the host CPU and the video.

Streaming and optimizing each make the pipeline faster on their own, and together they
make it 5.8 times faster than step 1. Only step 4 keeps the device busy.

## Before you start

Tracy is optional. Without it you can still profile any pipeline: the per-operator
report in [Profiling](profiling.md) and `axzoo benchmark` need nothing beyond the SDK.
Tracy adds the timeline on top, and for that you need four things.

**The Tracy wheel of `axelera-runtime2`.** The release wheel has no Tracy code, so a
capture has nothing to connect to. Install the Tracy wheel of your SDK's version and
check it as [Install the Tracy wheel](../tracy-profiling.md#install-the-tracy-wheel)
describes. The wheel records nothing until a profiler connects, and keeps nothing in
memory while none is connected; [What it costs](../tracy-profiling.md#what-it-costs)
gives the cost of its zones.

**The Tracy tools, version 0.14.0.** You need `tracy-capture` to record a capture and
`tracy-csvexport` to print it, and the profiler window to look at it, all built from
Tracy 0.14.0, the version the wheel is built with. Tools of another version cannot
connect to the runtime or read its captures. [Build the Tracy
tools](../tracy-profiling.md#build-the-tracy-tools) gives the commands; this page runs
them from `~/tracy` as that section builds them. On a host without a desktop, build
only `tracy-capture` and `tracy-csvexport` there, and open the captures in the profiler
window on another machine.

**A YOLOv8n model exported by Ultralytics.** Export it as in the
[Quickstart](quickstart.md):

```python
from ultralytics import YOLO

YOLO("yolov8n.pt").export(format="axelera")
# Output: yolov8n_axelera_model/yolov8n.axm
```

An Ultralytics export carries the metadata that `.optimized()` reads to pick a fused
postamble kernel (see [Postamble](../../reference/pipeline-builder/postamble.md)). A model
without that metadata still runs, but step 3 then keeps the generic postamble.

**A video**, `clip.mp4`. Any H.264 file works; the numbers above come from a 480p one.

## The script

Save this as `timeline.py`. It builds the pipeline from the Quickstart and runs it the
way the step number says:

```python
import argparse
import time

from axelera.runtime import cv, op, scheduler

parser = argparse.ArgumentParser()
parser.add_argument('step', type=int, choices=[1, 2, 3, 4])
parser.add_argument('--model', default='yolov8n_axelera_model/yolov8n.axm')
parser.add_argument('--video', default='clip.mp4')
parser.add_argument('--device', default=None, help='for example metis-0-2d-0')
parser.add_argument('--frames', type=int, default=300)
parser.add_argument('--in-flight', type=int, default=4)
args = parser.parse_args()

pipeline = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(args.model),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
if args.step in (3, 4):
    pipeline = pipeline.optimized()


def frames(source):
    if args.step in (1, 3):
        for image in source:  # one frame at a time, on this thread
            yield pipeline(image)
    else:
        for image, detections in pipeline.stream(source, max_in_flight=args.in_flight):
            yield detections


with scheduler.create(devices=args.device), cv.create_source(args.video) as source:
    scheduler.current().tracing = True  # the [rt2] zones this tutorial plots
    for n, detections in enumerate(frames(source), start=1):
        if n == 10:
            start = time.perf_counter()  # skip model load and warm-up
        if n == args.frames:
            break
per_frame = (time.perf_counter() - start) / (n - 10)
print(f'step {args.step}: {per_frame * 1e3:.2f} ms per frame, {1 / per_frame:.1f} fps')
```

Steps 1 and 3 call the pipeline once per frame from your thread, so each frame starts
only after the previous one has finished. Steps 2 and 4 hand the video to
`pipeline.stream`, which runs up to `max_in_flight` frames at once on the scheduler's
worker threads and still returns the results in video order.

`scheduler.create(devices=...)` keeps the run on one device. Leave `--device` out on a
host with one Metis device. On a host with several, `axdevice` lists their names.

## Capture a run

Start `tracy-capture`, run the step, and wait for the capture to save:

```bash
~/tracy/b-capture/tracy-capture -o step1.tracy -a 127.0.0.1 -f &
python timeline.py 1
wait
```

`tracy-capture` waits for the script to start, records until it exits, and saves the
file. Start it before the script: the runtime records only while a profiler is
connected, so anything that runs before the capture connects is not in it. Keep the runs
short, because a capture grows with every frame. Repeat with `2`, `3` and `4`.

Print the statistics of a capture, one row per zone name:

```bash
~/tracy/b-csvexport/tracy-csvexport step1.tracy | cut -d, -f1,6,7,8 | column -s, -t
```

The columns are the zone name, the number of calls, and the mean and minimum duration in
nanoseconds. The extracts on this page are rows of that output, put in pipeline order.
The first call of an operator includes the model load and warm-up, which raises its mean.
Where a mean is far above its minimum, read the minimum as well.

To see the timeline, open the file in the profiler window: start
`~/tracy/b-profiler/tracy-profiler` and choose **Open saved trace**.

### What the zones are called

Each operator call is a zone named `[rt2] <operator>`, nested inside the container that
called it. The native kernels inside an operator are `[rt2][cpp] <kernel>` zones. The
scheduler adds these:

| Zone | What it covers |
|---|---|
| `[rt2] frame` | one frame through the pipeline, on a worker thread (streamed runs only) |
| `[rt2] source pull (wait for frame)` | taking the next decoded frame from the video source |
| `[rt2] wait for core` | waiting for a free AIPU core |
| `[rt2] core.switch (load model instance)` | loading the model on a core, once per core |
| `[rt2] run_async (submit)` | handing the frame to the device |
| `[rt2] wait for device` | waiting until the device returns the frame |

The video decoder runs on its own thread. Its `[rt2][cpp] emit frame (wait for consumer)`
zone is the decoder waiting for the pipeline to take the next frame.

Every `[rt2]` and `[rt2][cpp]` zone of a frame carries the frame's number as its value,
shown in the zone's tooltip. For a frame of a video that is the decoder's frame number,
which the decoder's own zones carry too, so you can follow one frame from decode to
result. That holds in all four steps: a pipeline called directly, as in steps 1 and 3,
numbers its zones the same way as `stream` does. [What the zones
show](../tracy-profiling.md#what-the-zones-show) gives the full rule, for arrays and for
several streams too.

### Measure the device share

`[rt2] wait for device` starts after a frame is handed to the device and ends when its
result is back. While at least one such zone is open, the device has work. Save this as
`device_share.py`:

```python
import sys

calls = []
with open(sys.argv[1]) as f:
    next(f)  # header
    for line in f:
        name, _, _, start, duration, _, _ = line.rstrip('\n').rsplit(',', 6)
        if name == '[rt2] wait for device':
            calls.append((int(start), int(start) + int(duration)))
calls = sorted(calls)[10:]  # skip model load and warm-up

window = max(end for _, end in calls) - calls[0][0]
busy = covered = 0
for start, end in calls:
    if end > covered:
        busy += end - max(start, covered)
        covered = end
total = sum(end - start for start, end in calls)
print(f'{len(calls)} device calls, {window / len(calls) / 1e6:.2f} ms per frame')
print(f'device call mean: {total / len(calls) / 1e6:.2f} ms')
print(f'device busy:      {100 * busy / window:.1f}% of the time')
print(f'calls in flight:  {total / window:.2f} on average')
```

Run it on one zone event per row, which `tracy-csvexport -u` prints:

```bash
~/tracy/b-csvexport/tracy-csvexport -u -f 'wait for device' step1.tracy > step1.csv
python device_share.py step1.csv
```

The time per frame it prints is the spacing of the device calls, and agrees with the
script's own timer to within 0.1 ms in these runs.

### Draw the timeline per operator

The profiler window draws one lane per thread. To compare runs on paper, it also helps to
draw one row per operator. `plot_timeline.py` reads the `tracy-csvexport -u` output and
draws every operator call in a time window as a bar, colored by pipeline stage. Calls of
one operator that overlap in time (frames in flight on different threads) stack into
sub-lanes, and the row label says how many, for example `AxRuntimeModel  x4`. These
figures come from the same capture data and complement the profiler window; they do not
replace it.

It needs matplotlib, which the SDK does not install:

```bash
pip install matplotlib
~/tracy/b-csvexport/tracy-csvexport -u step1.tracy > step1-events.csv
python plot_timeline.py step1-events.csv --title "1. op.seq, called from a Python loop" -o step1.png
```

By default the window is the 50 ms in the middle of the capture, which is past the
warm-up for a run of 300 frames. Use `--start-ms` (from the first zone) and `--width-ms`
to choose another one, and keep the width the same when you compare runs. Pass two CSV
files and two titles to draw two panels side by side, and `--theme light` for a light
background.

```python
"""Draw a per-operator timeline from `tracy-csvexport -u` output.

One row per operator, in the order the pipeline first ran them. Every call in the
time window is a bar. Calls of one operator that overlap in time (frames in flight on
different threads) stack into sub-lanes, and the row label gives how many: `x8`.
Bars are colored by pipeline stage. A bar shorter than two pixels is drawn two pixels
wide, so that short calls stay visible.

    tracy-csvexport -u step1.tracy > step1.csv
    python plot_timeline.py step1.csv --title "Step 1" -o step1.png

Pass two CSV files (and two titles) to draw two panels side by side.
"""

import argparse
import collections

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Scheduler zones and containers: they wrap the operator calls, so they get no row.
NOT_OPERATORS = {
    'frame',
    'LoadedSeq',
    'Seq',
    'Par',
    'wait for core',
    'core.switch (load model instance)',
    'run_async (submit)',
    'wait for device',
    'prefix (split_at preprocessing)',
}
WAIT = 'source pull (wait for frame)'

# (stage, operators). An operator not listed here is drawn as 'other'.
STAGES = [
    ('preprocess', {'ColorConvert', 'Letterbox', 'ToTensor', 'ResizeClOperator', 'Resize'}),
    ('layout and quantize', {'Transpose', 'Quant', 'Pad'}),
    ('device', {'AxRuntimeModel'}),
    ('depad and dequantize', {'Depad', 'Dequant', '_ListUnpack'}),
    ('postamble', {'postamble', 'UltralyticsYoloDecode'}),
    ('decode', {'DecodeDetections', 'Nms'}),
    ('result', {'ToImageSpace', 'AxDetection'}),
]

THEMES = {
    'dark': {
        'surface': '#1a1a19',
        'text': '#f0efec',
        'text2': '#c3c2b7',
        'muted': '#898781',
        'grid': '#2c2c2a',
        'axis': '#383835',
        'stages': ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9'],
    },
    'light': {
        'surface': '#fcfcfb',
        'text': '#0b0b0b',
        'text2': '#52514e',
        'muted': '#898781',
        'grid': '#e1e0d9',
        'axis': '#c3c2b7',
        'stages': ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6'],
    },
}


def read_events(path):
    """Return {operator: [(start_ns, end_ns), ...]} and the first start of each operator."""
    events = collections.defaultdict(list)
    with open(path) as f:
        next(f)  # header
        for line in f:
            name, _, _, start, duration, _, _ = line.rstrip('\n').rsplit(',', 6)
            if not name.startswith('[rt2] '):
                continue  # [rt2][cpp] kernels run inside an operator's bar
            name = name[len('[rt2] '):]
            if name in NOT_OPERATORS:
                continue
            events[name].append((int(start), int(start) + int(duration)))
    first = {name: min(s for s, _ in calls) for name, calls in events.items()}
    return events, first


def sub_lanes(calls):
    """Give each call the first sub-lane that is free at its start."""
    lane_ends, placed = [], []
    for start, end in sorted(calls):
        for i, lane_end in enumerate(lane_ends):
            if lane_end <= start:
                lane_ends[i] = end
                break
        else:
            i = len(lane_ends)
            lane_ends.append(end)
        placed.append((start, end, i))
    return placed, len(lane_ends)


def stage_of(name):
    if name == WAIT:
        return 'wait'
    for stage, names in STAGES:
        if name in names:
            return stage
    return 'other'


def draw_panel(ax, path, title, start_ms, width_ms, theme):
    t = THEMES[theme]
    colour = {stage: c for (stage, _), c in zip(STAGES, t['stages'])}
    colour['wait'] = colour['other'] = t['muted']
    events, first = read_events(path)
    origin = min(first.values())
    if start_ms is None:  # the middle of the capture
        last = max(e for calls in events.values() for _, e in calls)
        start_ms = ((last - origin) / 2) / 1e6 - width_ms / 2
    w0 = origin + start_ms * 1e6
    w1 = w0 + width_ms * 1e6
    min_bar = width_ms / 450  # about two pixels

    y, ticks, labels, used = 0.0, [], [], []
    for name in sorted(events, key=first.get):
        calls = [(s, e) for s, e in events[name] if e > w0 and s < w1]
        if not calls:
            continue
        placed, lanes = sub_lanes(calls)
        stage = stage_of(name)
        for s, e, lane in placed:
            x = (max(s, w0) - w0) / 1e6
            width = max((min(e, w1) - max(s, w0)) / 1e6, min_bar)
            ax.broken_barh([(x, width)], (y + lane, 0.8), facecolors=colour[stage], linewidth=0)
        ticks.append(y + lanes / 2 - 0.1)
        labels.append(f'{name}  x{lanes}' if lanes > 1 else name)
        if stage not in used:
            used.append(stage)
        y += lanes + 0.6

    ax.set_facecolor(t['surface'])
    ax.set_xlim(0, width_ms)
    ax.set_ylim(y, -0.6)  # pipeline order from the top
    ax.set_yticks(ticks, labels, color=t['text'], fontsize=9)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', colors=t['muted'], labelcolor=t['text2'], labelsize=9)
    ax.set_xlabel(f'time (ms) from {start_ms:.1f} ms into the capture', color=t['text2'], fontsize=9)
    ax.grid(axis='x', color=t['grid'], linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(t['axis'])
    ax.set_title(title, loc='left', color=t['text'], fontsize=11, pad=10)
    return used, colour, y


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('csv', nargs='+', help='tracy-csvexport -u output, one file per panel')
    parser.add_argument('--title', action='append', default=[], help='one per panel')
    parser.add_argument('--start-ms', type=float, action='append', default=[],
                        help='window start in ms from the first zone, one per panel '
                             '(default: the middle of the capture)')
    parser.add_argument('--width-ms', type=float, default=50.0)
    parser.add_argument('--theme', choices=sorted(THEMES), default='dark')
    parser.add_argument('-o', '--output', default='timeline.png')
    args = parser.parse_args()

    n = len(args.csv)
    titles = args.title + args.csv[len(args.title):]
    starts = args.start_ms + [None] * (n - len(args.start_ms))
    t = THEMES[args.theme]
    fig, axes = plt.subplots(1, n, figsize=(11 * n, 6), squeeze=False)
    fig.patch.set_facecolor(t['surface'])
    used, rows = [], 0.0
    for ax, path, title, start in zip(axes[0], args.csv, titles, starts):
        stages, colour, height = draw_panel(ax, path, title, start, args.width_ms, args.theme)
        used += [s for s in stages if s not in used]
        rows = max(rows, height)
    fig.set_size_inches(11 * n, 1.6 + 0.26 * rows)
    order = [s for s, _ in STAGES] + ['wait', 'other']
    handles = [Patch(color=colour[s], label=s) for s in order if s in used]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               labelcolor=t['text2'], fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.output, dpi=150, facecolor=t['surface'])


if __name__ == '__main__':
    main()
```

Steps 1 and 4 side by side, 50 ms of each:

![Per-operator timeline of step 1 and step 4, 50 ms each](../../images/tracy-timeline-step1-vs-step4.png)

In step 1 the 50 ms hold a little over two frames, and each operator runs once per frame,
one after the other. In step 4 they hold about twelve frames (50 ms at 4.06 ms each): the
preprocess and the decode are short bars, and up to four `AxRuntimeModel` calls overlap.

## Step 1: one frame at a time

```bash
python timeline.py 1
```

```
step 1: 23.50 ms per frame, 42.5 fps
```

```
290 device calls, 23.44 ms per frame
device call mean: 5.38 ms
device busy:      23.0% of the time
calls in flight:  0.23 on average
```

![Per-operator timeline of step 1, 50 ms](../../images/tracy-timeline-step1.png)

To look at the same run in the profiler window, open `step1.tracy` as [In the profiler window](../tracy-profiling.md#in-the-profiler-window)
describes and zoom to three consecutive frames.

The timeline has two lanes with zones. Your script's thread runs every operator of the
pipeline in order, frame after frame. The `rt2 video decode` thread decodes the video and
spends most of its time in `emit frame (wait for consumer)`: the decoder is ahead, and
the pipeline is what sets the pace.

On your thread, each frame runs the operators you wrote and the ones that `op.load` adds
around the model: `Transpose`, `Quant` and `Pad` before the device, `Depad`, `Dequant`,
`Transpose` and `postamble` after it. `postamble` runs the model's last layers on
onnxruntime.

```
name                                       counts  mean_ns    min_ns
[rt2] ColorConvert                         300     1888206    647704
[rt2] Letterbox                            300     491468     424244
[rt2] ToTensor                             300     689720     568040
[rt2] LoadedSeq                            300     21988451   17981634
[rt2] Transpose                            600     26350      20845
[rt2] Quant                                300     1827078    1495490
[rt2] Pad                                  300     2799749    2329026
[rt2] AxRuntimeModel                       300     7251986    5535557
[rt2] run_async (submit)                   300     61001      49004
[rt2] wait for device                      300     5390233    5337374
[rt2] Depad                                300     33565      23916
[rt2] Dequant                              300     1165423    967619
[rt2] postamble                            300     8819880    7409662
[rt2] DecodeDetections                     300     1011950    866731
[rt2] Nms                                  300     50444      36244
[rt2] ToImageSpace                         300     128679     84034
[rt2] AxDetection                          300     58232      40571
```

The device works for 5.4 ms of each 23.5 ms frame. For the rest, your thread runs host
operators and the device has nothing to do, which is the 23.0% busy share. The largest
host costs are `postamble` (8.8 ms), `Pad` (2.8 ms), `ColorConvert` (1.9 ms on average,
0.6 ms at its shortest) and `Quant` (1.8 ms).

## Step 2: several frames in flight

Change only how the frames reach the pipeline:

```python
for image, detections in pipeline.stream(source, max_in_flight=4):
    ...
```

```
step 2: 6.98 ms per frame, 143.3 fps
```

```
293 device calls, 6.92 ms per frame
device call mean: 5.82 ms
device busy:      42.9% of the time
calls in flight:  0.84 on average
```

![Per-operator timeline of step 2, 50 ms](../../images/tracy-timeline-step2.png)

In the profiler window ([In the profiler window](../tracy-profiling.md#in-the-profiler-window)), zoom `step2.tracy` to about 30 ms and hover a
`[rt2] frame` zone to see its frame number.

The operators now run on the scheduler's worker threads, one lane per thread named
`ax-scheduler_<n>`. Each frame is one `[rt2] frame` zone with the same operators nested
inside it as in step 1, and up to four of them are open at once, one per frame in flight.
Your script's thread shows only `[rt2] source pull (wait for frame)`: it takes frames from
the decoder and hands them to the workers.

The `[rt2] core.switch (load model instance)` zone appears four times instead of once: the
scheduler loads the model on each of the four AIPU cores, so frames on different workers
can use the device at the same time.

```
name                                       counts  mean_ns    min_ns
[rt2] source pull (wait for frame)         303     68437      13570
[rt2] frame                                303     30732021   22383457
[rt2] AxRuntimeModel                       303     6905675    5646395
[rt2] wait for device                      303     5844107    5291807
[rt2] core.switch (load model instance)    4       50237131   46666589
[rt2] postamble                            303     8900901    7573546
```

The figure shows the frames entering in pairs: two `ColorConvert` calls start together,
the two frames move through the pipeline side by side, and the next pair starts about
12 to 18 ms later. Each pair spends about 9 ms in `postamble` after its device calls, and
in this window the device has nothing to do from about 16 ms to 24 ms and again after
42 ms. Over the whole run, 95 of the 302 gaps between one frame's start and the next are
longer than 10 ms.

One frame takes as long as in step 1 or longer (`[rt2] frame` is 22.4 ms at its shortest,
30.7 ms on average), but several run side by side, so a frame finishes every 7.0 ms. The
device is busy 42.9% of the time. It is still idle for more than half the run, because each
frame spends about 24 ms on host operators for 5.8 ms on the device.

## Step 3: the optimized pipeline

Go back to the loop of step 1, and optimize the pipeline:

```python
pipeline = pipeline.optimized()
```

```
step 3: 11.49 ms per frame, 87.0 fps
```

```
290 device calls, 11.46 ms per frame
device call mean: 7.40 ms
device busy:      64.5% of the time
calls in flight:  0.65 on average
```

![Per-operator timeline of step 3, 50 ms](../../images/tracy-timeline-step3.png)

In the profiler window ([In the profiler window](../tracy-profiling.md#in-the-profiler-window)), open `step3.tracy` at the same zoom as step 1 to
compare the two.

`.optimized()` replaces runs of operators with one operator that does the same work in a
single pass. The timeline shows the new names:

```
name                                       counts  mean_ns    min_ns
[rt2] ResizeClOperator                     300     2622442    1673836
[rt2][cpp] ResizeCl.run_quantized          300     940780     849237
[rt2] LoadedSeq                            300     9730657    7579135
[rt2] AxRuntimeModel                       300     9636765    7491545
[rt2] wait for device                      300     7394579    6711164
[rt2] UltralyticsYoloDecode                300     647899     619071
[rt2][cpp] yolo_grid_decode                300     366125     344549
[rt2] Nms                                  300     175899     146341
[rt2] ToImageSpace                         300     349500     281330
[rt2] AxDetection                          300     150771     122567
```

`ResizeClOperator` replaces `ColorConvert`, `Letterbox`, `ToTensor`, `Transpose`, `Quant`
and `Pad`. It converts, resizes, quantizes and pads the frame in one kernel. In step 1 those
six operators took 7.7 ms per frame (sum of their means); here the one operator takes 2.6 ms.

`UltralyticsYoloDecode` replaces `Depad`, `Dequant`, `Transpose`, `postamble` and
`DecodeDetections`. It decodes the boxes straight from the device's int8 output, without
building float tensors first. Those operators took 11.1 ms per frame in step 1; here it
takes 0.6 ms.

The frame is down from 23.5 ms to 11.5 ms, and the device is busy 64.5% of the time. The
fused preprocess can give slightly different pixels from the separate operators; see
[Pipeline Overview](../../reference/pipeline-builder/pipeline-overview.md) before you compare
outputs bit by bit.

In these runs a device call took longer in the optimized pipeline (7.40 ms against
5.38 ms in step 1). The time per frame dropped because the host work around the call
dropped.

## Step 4: optimized and streamed

Run the optimized pipeline through `stream`:

```bash
python timeline.py 4
```

```
step 4: 4.06 ms per frame, 246.1 fps
```

```
293 device calls, 4.00 ms per frame
device call mean: 7.48 ms
device busy:      94.4% of the time
calls in flight:  1.87 on average
```

![Per-operator timeline of step 4, 50 ms](../../images/tracy-timeline-step4.png)

In the profiler window ([In the profiler window](../tracy-profiling.md#in-the-profiler-window)), zoom `step4.tracy` to about 20 ms to see the
`[rt2] wait for device` zones of the eight `ax-scheduler_<n>` lanes overlap.

Each `[rt2] frame` is now mostly `ResizeClOperator` and `[rt2] wait for device`, and the
waits of different workers overlap: up to four frames are on the device at once, 1.87 on
average, and there is a frame on the device during 94.4% of the run. All eight worker
threads (two per AIPU core) take frames.

`ResizeClOperator` takes longer than in step 3 (6.1 ms on average against 2.6 ms), but its
kernel, `[rt2][cpp] ResizeCl.run_quantized`, does not (1.2 ms against 0.9 ms). An operator
zone much longer than its kernel usually means a wait for the Python lock, which the eight
workers share.

```
name                                       counts  mean_ns    min_ns
[rt2] source pull (wait for frame)         303     234259     50829
[rt2] frame                                303     18313707   8359037
[rt2] ResizeClOperator                     303     6080951    977127
[rt2] AxRuntimeModel                       303     9861354    6473686
[rt2] wait for core                        303     84568      22350
[rt2] core.switch (load model instance)    4       42377836   27417432
[rt2] wait for device                      303     7500663    14440
[rt2] UltralyticsYoloDecode                303     1235187    246660
```

To follow one frame, filter the event rows by its number. The value column holds the
number and its hexadecimal form, for example `100 [0x64]`:

```bash
~/tracy/b-csvexport/tracy-csvexport -u -f '[rt2]' step4.tracy | awk -F, '$7 ~ /^100 /'
```

In this capture frame 100 was decoded 122 ms before the pipeline took it: the decoder
reads ahead into a queue of 30 frames, and 30 frames at 4.06 ms each is about 122 ms. Its
`[rt2] frame` zone on one worker took 14.2 ms: 4.2 ms in `ResizeClOperator`, 7.6 ms in
`[rt2] wait for device`, and 1.6 ms for the decode and the result.

More frames in flight do not help once the device is busy. With `--in-flight 8`, two runs
gave 4.23 and 4.04 ms per frame, and each device call waited longer (8.60 and 9.66 ms
against 7.48 ms).

## Where to go next

- [Profiling](profiling.md) reports the same pipeline as a table of per-operator times,
  with no Tracy build needed.
- [Postamble](../../reference/pipeline-builder/postamble.md) explains which kernel
  `.optimized()` picks for a model's postamble, and how to choose one yourself.
- [Multi-Core Sharding](multi-core-sharding.md) compiles a model to run one frame on
  several cores, so that one frame can finish sooner.
