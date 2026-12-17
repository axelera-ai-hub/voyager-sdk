---
title: "Profile a Pipeline with Tracy"
---
# Profile a Pipeline with Tracy

[Tracy](https://github.com/wolfpld/tracy) is a timeline profiler. The GStreamer operators
(`libaxstreamer.so`, `libgstaxstreamer.so`) and the Pipeline Builder runtime (`axelera-runtime2`)
carry optional Tracy zones. A build with them on shows every pipeline stage, the wait between
stages, and the device submit, per frame and per thread. This page covers the whole path: the
build, a capture, and reading it on the command line or in the profiler window.

Tracy is off by default. A build with it off has no Tracy code and no Tracy dependency. A build
with it on records nothing until a profiler connects (see [What it costs](#what-it-costs)).

## Quickstart

On an SDK installed with pip ([Install the SDK](../user-guides/sdk-install.md)), in the
repository, with the environment activated:

```bash
# 1. The operators, built with Tracy
make operators AX_ENABLE_TRACY=ON

# 2. Tracy's command-line tools, once (see "Build the Tracy tools")
git clone --branch v0.14.0 --depth 1 https://github.com/wolfpld/tracy.git ~/tracy
cmake -S ~/tracy/capture -B ~/tracy/b-capture -DCMAKE_BUILD_TYPE=Release
cmake --build ~/tracy/b-capture -j
cmake -S ~/tracy/csvexport -B ~/tracy/b-csvexport -DCMAKE_BUILD_TYPE=Release
cmake --build ~/tracy/b-csvexport -j

# 3. A model for the GStreamer pipeline
./deploy.py yolov8s-coco

# 4. Refresh the GStreamer registry after every operator rebuild (see "Troubleshooting")
GST_PLUGIN_PATH=$PWD/operators/lib gst-inspect-1.0 axinference > /dev/null

# 5. Capture while the pipeline runs
~/tracy/b-capture/tracy-capture -o yolo.tracy -a 127.0.0.1 -f &
./inference.py yolov8s-coco media/h264/traffic1_480p.mp4 --pipe=gst --display none --frames 300
wait

# 6. Read it
~/tracy/b-csvexport/tracy-csvexport yolo.tracy | cut -d, -f1,4- | column -s, -t
```

---

## Prerequisites

- The SDK installed with pip and its environment activated, in a clone of the repository (see
  [Install the SDK](../user-guides/sdk-install.md))
- A Metis device (`axdevice` lists it)
- A C++ compiler and CMake, which `make operators` already needs
- Network access for the first Tracy build, which downloads the Tracy v0.14.0 source from
  github.com. Without it, see [Build without network access](#build-without-network-access).

## Build the operators with Tracy

```bash
make operators AX_ENABLE_TRACY=ON     # with Tracy
make operators AX_ENABLE_TRACY=OFF    # without it again
```

Without the option, a later `make operators` keeps the setting the last build used. Changing the
value reconfigures and rebuilds the operators. If the configure with Tracy fails, for example
because github.com cannot be reached, `make operators` configures the operators back without Tracy
and leaves the installed libraries as they were, so the next `make operators` works as before.

Check the result:

```bash
readelf -d operators/lib/libaxstreamer.so    | grep -c 'NEEDED.*libTracyClient'   # 1
readelf -d operators/lib/libgstaxstreamer.so | grep -c 'NEEDED.*libTracyClient'   # 1
ls operators/lib/libTracyClient.so.0.14.0
```

### Where the Tracy client comes from

A process must load exactly one `libTracyClient.so`. Each copy starts its own profiler connection
and listen socket, so a second copy records a second capture that matches nothing, and no error is
printed. [`operators/AxTracy.cmake`](../../operators/AxTracy.cmake) resolves the client in this
order:

1. **The runtime's client.** An `axelera-runtime` built with Tracy ships its client in
   `$AXELERA_RUNTIME_DIR/lib`. The operators link that one, so the runtime zones and the operator
   zones land in one capture. The runtime the SDK installs is built without Tracy, so this step
   finds nothing there.
2. **A client built here.** Otherwise, the build downloads Tracy v0.14.0, checks its SHA-256,
   builds the client in the build directory and installs only `libTracyClient.so.0.14.0` into
   `operators/lib`, next to the operator libraries.

The client is built with these options, and with them only:

| Option | Effect |
|---|---|
| `TRACY_ON_DEMAND` | Nothing is recorded until a profiler connects |
| `TRACY_ONLY_LOCALHOST`, `TRACY_NO_BROADCAST` | Only a profiler on the same machine can connect, and the client does not announce itself (see `AX_TRACY_NETWORK` below) |
| `TRACY_NO_CODE_TRANSFER`, `TRACY_NO_CALLSTACK`, `TRACY_NO_SAMPLING`, `TRACY_NO_CONTEXT_SWITCH`, `TRACY_SYMBOL_OFFLINE_RESOLVE` | A capture holds timing only: no source code, call stacks, samples or context switches |
| `TRACY_NO_CRASH_HANDLER` | The client installs no signal handlers in the application |

The zones of the operators and of runtime2 carry no source file or function name either. What a
capture holds is the zone names and their line numbers, their timing, thread names, and the host
information Tracy always sends (CPU, OS, `user@hostname`, the program path).

### Build without network access

Build the client once on a machine with network access, with the options above, and copy its
install prefix to the machine without:

```bash
git clone --branch v0.14.0 --depth 1 https://github.com/wolfpld/tracy.git tracy
cmake -S tracy -B tracy/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/tracy-client \
    -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON -DTRACY_STATIC=OFF -DTRACY_ENABLE=ON \
    -DTRACY_ON_DEMAND=ON -DTRACY_ONLY_LOCALHOST=ON -DTRACY_NO_BROADCAST=ON \
    -DTRACY_NO_CODE_TRANSFER=ON -DTRACY_NO_CALLSTACK=ON -DTRACY_NO_SAMPLING=ON \
    -DTRACY_NO_CONTEXT_SWITCH=ON -DTRACY_SYMBOL_OFFLINE_RESOLVE=ON -DTRACY_NO_CRASH_HANDLER=ON
cmake --build tracy/build --target install -j
```

Then point the operator build at it:

```bash
make operators AX_ENABLE_TRACY=ON CMAKE_EXTRA_ARGS=-DCMAKE_PREFIX_PATH=/path/to/tracy-client
```

A client built without `TRACY_ON_DEMAND` is refused: it changes the layout that the code compiled
against the client reads. One built without any other option above builds, with a warning that
names the options it lacks.

## Build the Tracy tools

The tools must be built from the same Tracy version as the client, v0.14.0, because captures are
version-stamped. The profiler window needs CMake 3.25 or newer.

On Ubuntu, these packages let the tools build against system libraries. Without them the tools'
CMake downloads and builds some dependencies from source, capstone and zstd among them, which takes
longer. The profiler window's file dialog needs `libdbus-1-dev`, which it does not download:

```bash
sudo apt install libcapstone-dev libdbus-1-dev libfreetype-dev libglfw3-dev libtbb-dev libzstd-dev \
    libegl-dev libwayland-dev libxkbcommon-dev wayland-protocols
```

| Package | Used by |
|---|---|
| `libcapstone-dev` | disassembly in the profiler |
| `libdbus-1-dev` | profiler |
| `libfreetype-dev` | profiler fonts |
| `libglfw3-dev` | profiler window, X11 backend (`-DLEGACY=ON`) |
| `libtbb-dev` | profiler, `tracy-capture`, `tracy-csvexport` |
| `libzstd-dev` | trace compression |
| `libegl-dev`, `libwayland-dev`, `libxkbcommon-dev`, `wayland-protocols` | profiler window, Wayland backend |

```bash
git clone --branch v0.14.0 --depth 1 https://github.com/wolfpld/tracy.git ~/tracy

# Headless capture into a file
cmake -S ~/tracy/capture -B ~/tracy/b-capture -DCMAKE_BUILD_TYPE=Release
cmake --build ~/tracy/b-capture -j

# Statistics of a capture as CSV
cmake -S ~/tracy/csvexport -B ~/tracy/b-csvexport -DCMAKE_BUILD_TYPE=Release
cmake --build ~/tracy/b-csvexport -j

# Profiler window (needs a desktop)
cmake -S ~/tracy/profiler -B ~/tracy/b-profiler -DCMAKE_BUILD_TYPE=Release -DLEGACY=ON
cmake --build ~/tracy/b-profiler -j
```

On Ubuntu 22.04, `-DLEGACY=ON` is required. Without it, the profiler uses its Wayland backend,
which needs libwayland 1.22, and 22.04 ships 1.20. The build then fails with
`'wl_display_dispatch_timeout' was not declared in this scope`. On newer releases, `-DLEGACY=ON`
is optional.

## Deploy a model

> [!NOTE]
> `deploy.py` and `inference.py` belong to the deprecated YAML pipeline flow. To trace a Pipeline
> Builder pipeline, see [Tracy Timeline](pipeline-builder/tracy-timeline.md).

The GStreamer pipeline (`inference.py --pipe=gst`) runs a model that `deploy.py` built:

```bash
./deploy.py yolov8s-coco
```

This takes a few minutes and writes `build/yolov8s-coco/`. Deployment builds no operator code, so
it needs no Tracy option: a model deployed before Tracy was turned on is traced as well.

## Capture a run

### Refresh the GStreamer registry first

After every operator rebuild, run:

```bash
GST_PLUGIN_PATH=$PWD/operators/lib gst-inspect-1.0 axinference > /dev/null
```

A changed plugin makes GStreamer rescan it in a short-lived `gst-plugin-scanner` process. That
process loads the plugin, starts its own Tracy client and exits. A capture started at that moment
connects to the scanner instead of the pipeline, and records nothing (`Zones: 0`,
`Elapsed time` in nanoseconds).

### Headless, into a file

```bash
~/tracy/b-capture/tracy-capture -o yolo.tracy -a 127.0.0.1 -f &
./inference.py yolov8s-coco media/h264/traffic1_480p.mp4 --pipe=gst --display none --frames 300
wait
```

`tracy-capture` waits for a client, connects as soon as the pipeline starts, records until the
pipeline exits, and saves the file. `-f` overwrites an existing file. Add `-s <seconds>` to stop
earlier. Start the capture first: the client records only while a profiler is connected, so what
runs before the capture connects is not in it. Keep runs short with `--frames`, because a capture
grows with every frame.

Expect a summary like this:

```
Zones: 9,856
Elapsed time: 2 s
Saving trace... done!
```

### Live, in the profiler window

Start `~/tracy/b-profiler/tracy-profiler`, click **Connect**, then start the pipeline. On a
machine without a desktop, capture headless and open the file in the profiler on another machine
with **Open saved trace**.

The client listens on localhost only and does not announce itself. To profile live from another
machine, forward the port over SSH, `ssh -L 8086:localhost:8086 <host>`, and connect the profiler
to `127.0.0.1`.

To let a profiler connect directly instead, build the client with `AX_TRACY_NETWORK=ON`:

```bash
make operators AX_ENABLE_TRACY=ON AX_TRACY_NETWORK=ON
```

The client then listens on every interface and announces itself, so any host on the network can
connect and read what a capture holds: the zone names and timings, thread names, and the host
information above. Like `AX_ENABLE_TRACY`, the setting is kept for later builds;
`AX_TRACY_NETWORK=OFF` turns it off.

Each process with a client listens on port 8086, or on the next free one if another process holds
it. To pick the port, set `TRACY_PORT=<port>` for the pipeline and pass `-p <port>` to
`tracy-capture`.

## Read the capture

### On the command line

`tracy-csvexport` prints one row per zone name. `cut` drops the source file and line columns:

```bash
~/tracy/b-csvexport/tracy-csvexport yolo.tracy | cut -d, -f1,4- | column -s, -t
```

An extract from a 300-frame `yolov8s-coco` run:

```
name                                          total_ns    total_perc  counts  mean_ns   min_ns   max_ns
[gst] AxRuntimeInference::execute             527615930   24.384881   80      6595199   2067721  6872717
[gst][post] collect (wait for device)         416043631   19.228333   77      5403164   2494     5875462
[gst][pre] transform_resize_0                 234571774   10.841229   326     719545    221565   1935336
[gst][pre] inplace_normalize_0                218251892   10.086971   324     673616    178510   1294323
[gst][post] decode_yolov8_0                   173392619   8.013705    304     570370    247594   2990956
[gst][pre] transform_padding_0                163437517   7.553609    322     507569    223980   1048104
[gst][?] transform_colorconvert_0             132614915   6.129078    328     404313    93915    6615378
[gst][post] inplace_nms_0                     6505593     0.300670    304     21399     6816     95672
```

- **`total_perc`** is a zone's total time as a percentage of the capture. Zones on different
  threads run at the same time, so a value over 100% is normal.
- **A large `max_ns` on waiting zones** is usually the start of the run, while the first batch
  waits for the device. It inflates `mean_ns` and `total_ns`, so compare `min_ns` and the per-call
  zones of the steady state.
- **The inference zone** in this run is called 80 times for about 320 frames, because the model
  runs frames in batches of 4.

Useful options:

| Option | Output |
|---|---|
| `-e` | Self time: a zone's time minus the time of the zones inside it |
| `-f '[gst][pre]'` | Only zones whose name contains the text |
| `-u` | One row per zone event, with start time, duration and thread number |

`tracy-csvexport` exports thread numbers, not thread names. The thread names appear in the
profiler window.

### In the profiler window

- **Timeline:** one row per named thread, in pipeline order (distributor, pre-processing, inference
  dispatch, post-processing, collector), then the GStreamer threads.
- **Find zone:** type a tag such as `[gst][pre]` to select a stage.
- **Statistics:** totals per zone.
- **Gray zones** are waits: a thread blocked on the stage before or after it, not work.

## Profile a Pipeline Builder pipeline

The Pipeline Builder runtime (`axelera-runtime2`, which `axzoo run` and `axzoo benchmark` use)
carries the same kind of zones. Its Tracy build is a separate wheel of `axelera-runtime2`, built
with `AX_ENABLE_TRACY=ON`; the release wheel has no Tracy code. The Python zones are off until a
run switches them on: `axzoo run` and `axzoo benchmark` take `--trace tracy`, and your own code
sets `scheduler.current().tracing = True` before the pipeline runs (it holds for the whole
process). Off, the pipeline runs none of their code, Tracy wheel or not. With the Tracy wheel and
the switch, a capture shows:

- every operator of the pipeline, as `[rt2] <operator>`, nested under its `Seq` or model
- the scheduler: `[rt2] frame` around one frame, the source pull, the wait for a core,
  the submit to the device and the wait for its completion
- the native kernels, as `[rt2][cpp] <kernel>`, which the Tracy wheel records whenever a
  profiler is connected, switch or not: the postambles, NMS, the layout
  transforms, the OpenCL and Vulkan kernels and the video decoder. Without the switch only the
  decoder's zones carry a frame id, and the scheduler's and axruntime's threads keep their OS
  names, so a capture of the native zones alone cannot be followed frame by frame
- `[rt2][cpp] GIL reacquire` after a CPU kernel (the postambles, NMS, the layout transforms): the
  wait to take the Python lock back. The OpenCL and Vulkan kernels and the video decoder release
  the lock another way and have no such zone

### Install the Tracy wheel

Install the Tracy wheel of your SDK's `axelera-runtime2` version over the release one, and go back
the same way:

```bash
pip install --force-reinstall --no-deps axelera_runtime2-<version>-<python>-<platform>.whl   # the Tracy wheel
pip install --force-reinstall --no-deps axelera-runtime2==<version>                          # the release wheel again
```

The Tracy wheel carries its own `libTracyClient.so`, built with the options above. In a process
that also loads the operators built with Tracy, such as `inference.py`, both carry the same file
name, and the process loads the first one only, so it has one client.

Check the result:

```bash
python -c "from axelera.runtime2 import _tracing, _tracy; print(_tracing.AVAILABLE, _tracy.ON_DEMAND)"   # True True
```

`AVAILABLE` says the wheel has Tracy; a process traces only once a run switches it on.

### Capture

```bash
~/tracy/b-capture/tracy-capture -o rt2.tracy -a 127.0.0.1 -f &
axzoo run yolov8s-coco media/h264/traffic1_480p.mp4 --display none --frames 3000 --trace tracy
wait
```

The model comes from `axzoo build yolov8s-coco`, which needs no Tracy option.

Every process that imports the Tracy wheel has a client, test runs included. If another one is
running, `tracy-capture` may connect to it instead: give the pipeline its own `TRACY_PORT`.

### What the zones show

- **One frame** is a `[rt2] frame` zone on a scheduler worker thread (`ax-scheduler_<n>`).
  The operators nest inside it in pipeline order, each container (`Seq`, `Par`, `ForEach`, a
  loaded model) around its children. Use the self time (`tracy-csvexport -e`) to read a
  container's own cost.
- **Frame ids.** With the switch, every `[rt2]` and `[rt2][cpp]` zone carries its frame's id as its value, shown
  in the zone's tooltip and in the `value` column of `tracy-csvexport -u`. For a video that is
  the decoder's frame number, which the decoder thread's `[rt2][cpp]` zones carry too, so a
  frame can be followed from decode to delivery. The source pull carries the frame it pulled,
  and the last pull, the one that finds the stream ended, carries the number after the last
  frame's. A frame with no frame number, such as an array, gets its position in the stream. The
  CSV writes a value as `1000 [0x3e8]`, so filter one frame with
  `tracy-csvexport -u -f '[rt2]' rt2.tracy | awk -F, '$7 ~ /^1000 /'`.
  That number is the id's low 32 bits; the high bits say which stream the frame came from, so
  two streams never share an id. They are 0 for a single stream and for the first stream of
  `with_callback` or `as_available`, and the stream's index for the others: frame 1000 of
  stream 2 is `(2 << 32) | 1000`, `8589935592`. A frame with neither a frame number nor a
  stream, such as an array in a plain `batch` or a pipeline called directly (`pipeline(image)`),
  gets `0xFFFF` there and a number counted across the process. The decoder's own zones carry only
  the frame number. A `batch` or a tiled operator run while a frame runs, a cascade over that
  frame's detections, gives every item that frame's id, so the cascade's zones are found with its
  frame. The GStreamer path's `[gst]` zones carry the same layout: their stream index in the high
  bits and the pipeline's frame id in the low ones.
- **The device.** The chip inference op submits with `[rt2] run_async (submit)` and then waits in
  `[rt2] wait for device`. The runtime runs the inference on its own threads.
- **Waits** (gray): `[rt2] source pull (wait for frame)` on the thread driving the stream,
  `[rt2] wait for core` when every core is busy, `[rt2][cpp] emit frame (wait for consumer)`
  on the decoder thread when the pipeline is not taking frames as fast as they are decoded, and
  `[rt2][cpp] GIL reacquire` when a CPU kernel has finished and its thread waits for the Python
  lock.
  An operator zone much longer than its `[rt2][cpp]` children usually means a lock wait: with
  several frames in flight, threads take turns on the Python lock.

An operator's zone name is the name `OperatorProfiler` records it under: `name=` if it has one,
else its class name, which for an `@op.operator` function is the function's name.

## What it costs

A build with Tracy off has no Tracy code, and a runtime2 process that does not switch tracing on
runs none of its Python zone code. A build with it on, with no profiler connected, records nothing,
and keeps nothing in memory; each zone costs a check whether a profiler is connected.
Measured on one host (Intel Core i9-13900E, Ubuntu 24.04, Python 3.12, host only), against the
same process with every tracing switch of a build without Tracy turned off:

| What | With Tracy and tracing on, no profiler | Without |
|---|---|---|
| A call of 8 identity operators, `pipeline(image)` | 9.41 µs | 7.72 µs |
| A frame of that pipeline in `stream`, 1 in flight | 11.84 µs | 9.50 µs |

That is about 0.2 µs per operator zone, and 2.3 µs per frame for its 8 operator zones and the
scheduler's frame and pull zones. That is why tracing is a switch: a fast model streams
thousands of frames a second with several in flight, and their Python takes turns on one
interpreter lock, so every microsecond per frame costs throughput.

With no profiler connected, a process keeps no zones, so its memory does not grow. On the same host, a
process streaming that pipeline for 10 minutes, 11.7 million frames at 4 in flight, stayed at
114.2 MB resident from the first minute to the last. With a profiler connected, the client sends
what it records, and a capture grows with every frame.

## Zone names

Every zone name starts with a layer tag.

| Tag | Where it comes from |
|---|---|
| `[gst]` | GStreamer elements and the operator pipeline threads |
| `[gst][pre]`, `[gst][post]` | Operators of the pre-processing and post-processing stages |
| `[gst][?]` | Operators whose stage is not known at the call site |
| `[rt2]` | The Pipeline Builder's operators and scheduler (see "Profile a Pipeline Builder pipeline") |
| `[rt2][cpp]` | The Pipeline Builder's native kernels and video decoder |
| `[axr]` | The runtime itself. It appears only with an `axelera-runtime` built with Tracy |

The macros are defined in
[`operators/axstreamer/include/AxTracy.hpp`](../../operators/axstreamer/include/AxTracy.hpp).
To add a zone to an operator, include that header and write `AX_ZONE(PIPELINE, "[gst] my_step");`
at the start of a scope. The name must be a string literal.

Give each kernel its own zone. Where a call site chooses between kernels, open a zone in each
branch, named after the kernel. Where it runs several in turn, open one around each. A zone name
then has one cost, and neither the Statistics view nor a `tracy-csvexport` row averages two
different kernels. Only a fused kernel, one call that does several steps, is one zone.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Zones: 0`, `Elapsed time` in nanoseconds | The capture connected to `gst-plugin-scanner`. Refresh the registry (see "Capture a run") and capture again |
| `tracy-capture` waits forever | No client is running. Check that the operators were built with Tracy (`readelf`, see "Build the operators with Tracy") and that `GST_PLUGIN_PATH` starts with `operators/lib` |
| The start of the run is missing from the capture | The client records only while a profiler is connected. Start `tracy-capture` before the pipeline |
| No `[gst]` zones, but the pipeline runs | GStreamer loaded another copy of `libgstaxstreamer.so`. Put `$PWD/operators/lib` first in `GST_PLUGIN_PATH`, or run `rm -f ~/.cache/gstreamer-1.0/registry.*.bin` |
| No `[axr]` zones | Expected: the installed `axelera-runtime` is built without Tracy |
| `tracy-csvexport -u` rows split over two lines | A zone has text as well as a value; both go into the `value` column. The operators add no zone text |
| The profiler cannot connect from another machine | Expected by default: the client listens on localhost only. Forward the port, `ssh -L 8086:localhost:8086 <host>`, or rebuild with `make operators AX_TRACY_NETWORK=ON`. With the option on, also check that a firewall lets TCP 8086 and UDP 8086 (discovery) through |
| The profiler shows no source for a zone, and no call stacks or samples | Expected: the client is built without them (see "Where the Tracy client comes from") |
| CMake stops: the Tracy client "is built without TRACY_ON_DEMAND" | A client from `$AXELERA_RUNTIME_DIR` or `CMAKE_PREFIX_PATH` was built without it. Build one with the options in [Build without network access](#build-without-network-access) |
| CMake warns that the Tracy client "is built without ..." | That client lacks some of the other options, so a capture can carry more than timing |
| Two listeners on port 8086 (`ss -ltnp \| grep 8086`) | Two Tracy clients in one process. Check that only one `libTracyClient` path is loaded: `awk '/libTracyClient/{print $6}' /proc/<pid>/maps \| sort -u` |
| `libTracyClient.so.0.14.0 => not found` | `operators/lib` is missing the client. Rebuild with `make operators AX_ENABLE_TRACY=ON` |
| `The configure with AX_ENABLE_TRACY=ON failed` during `make operators` | The operators were configured back without Tracy and still work. If the Tracy download failed, see [Build without network access](#build-without-network-access); if a package is missing, install it and build with Tracy again |
| No `[rt2]` zones | With `_tracing.AVAILABLE` `False`, the release wheel of `axelera-runtime2` is installed: install the Tracy wheel. With `AVAILABLE` `True`, the run did not switch tracing on: pass `--trace tracy` to `axzoo run` or `axzoo benchmark`, or set `scheduler.current().tracing = True` before the pipeline runs |
| A Pipeline Builder capture has only a few zones, or the wrong ones | `tracy-capture` connected to another process that imports the Tracy wheel, such as a test run. Use a separate `TRACY_PORT` |
| Port 8086 is taken by another program | Set `TRACY_PORT=<port>` for the pipeline, and pass `-p <port>` to `tracy-capture` |
