---
title: "Driving the Vulkan Renderer"
---
# Driving the Vulkan Renderer

The Vulkan renderer draws frames for two kinds of application. One pushes frames at a
window the runtime owns and puts its own content into those frames; the
[Custom Vulkan Rendering](custom-vulkan-rendering.md) guide is for it. The other already
owns a window and a render loop - its own threads, its own pacing, its own layout - and
wants the renderer's device bring-up, video upload, primitives and pipelines inside that
loop. This guide is for the second kind. Everything here is reached through
`from axelera.runtime import display, display_vk, img`. On a host with the runtime2
package alone, where nothing provides the `axelera.runtime` facade, the same modules are
`from axelera.runtime2 import display, display_vk, img`; the renderer needs none of
runtime2's compiled modules, so it also runs from a source checkout on a platform with no
wheel, as [Running from a source checkout](#running-from-a-source-checkout) describes.

## Who owns what

| You own | The context owns |
|---------|------------------|
| The window and its surface, through a `SurfaceProvider` you write | The Vulkan instance, device and queues, chosen to suit your provider |
| The thread that renders, and how often it does | The render target your provider asked for, and any offscreen targets you ask for |
| Where each source lands, as a rect per source | The frame: fence waits, command recording, submission and presentation |
| Your sources, decoded and uploaded on threads of yours | The textures a frame samples, in as many slots as you ask for |
| Your pipelines, shaders and their resources | The built-in pipelines, and the order in which every pipeline's items are drawn |
| What you draw with the built-in primitives | The resources' per-frame hooks: upload, prepare, reset, finish |
| Which pixels you read back, and when you collect them | The copy out of the frame and the host memory it lands in |
| Frames a decoder already holds in dma-bufs, IOSurfaces or D3D11 textures, and their lifetime | The images over them, imported once per buffer and released after the last frame that sampled them |
| What to measure, and the sections of your own loop you time | The timestamps, the frame's own sections, the messages, and their publication once a frame completes |
| When a target changes size, and the canvases you sized to it | Rebuilding the target's images, and recovering a swapchain the surface no longer fits |

## Hello world

A frame from a thread of your own, drawn by a loop of your own. It is a complete
program: no window, no model, no video file. It renders offscreen, so it runs on any
machine with a Vulkan device.

```python
#!/usr/bin/env python3
"""A frame from a thread of your own, drawn by a loop of your own."""
import threading
import time

import numpy as np

from axelera.runtime import display_vk, img

WIDTH, HEIGHT = 640, 360


def frames():
    """Synthetic NV12 frames: a gray that brightens over time."""
    planes = np.full((HEIGHT * 3 // 2, WIDTH), 128, np.uint8)
    value = 0
    while True:
        planes[:HEIGHT] = value % 256
        yield img.Image.from_array(planes, 'NV12')
        value += 4


def upload(textures, published, stop):
    """The source's thread: fill a slot no frame is reading, publish it, 30 times a second."""
    for frame in frames():
        if stop.is_set():
            break
        slot = textures.acquire_slot(timeout=0.1)  # waits for a frame to free a slot
        if slot is None:
            continue  # no slot freed in time: drop this frame
        textures.upload_into(slot, frame)
        textures.publish(slot)
        published.set()
        time.sleep(1 / 30)


with display_vk.VKContext(display_vk.HeadlessSurfaceProvider('hello', (WIDTH, HEIGHT))) as ctx:
    store = ctx.resource_store(0)
    textures = ctx.video_textures('NV12', WIDTH, HEIGHT, slots=3)
    published, stop = threading.Event(), threading.Event()
    uploader = threading.Thread(target=upload, args=(textures, published, stop))
    uploader.start()
    published.wait()  # nothing to draw until the first publish

    pane = display_vk.VKCanvas.from_rect(0, 0, WIDTH, HEIGHT, (WIDTH, HEIGHT), (WIDTH, HEIGHT))
    draw = ctx.new_draw(store, pane)
    draw.emit_video(textures, source_rect=(0, 0, WIDTH // 2, HEIGHT // 2))
    tokens = []
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        tokens.append(ctx.draw_frame([draw]))  # each frame samples the newest published slot

    read = ctx.read_pixels()  # the next frame's pixels, on their way to the host
    tokens.append(ctx.draw_frame([draw]))

    stop.set()
    uploader.join()
    ctx.wait_idle()
    complete = all(ctx.frame_complete(t) for t in tokens)
    pixels = read.result()  # (HEIGHT, WIDTH, 4) uint8, BGRA, top-down
    grey = pixels[HEIGHT // 2, WIDTH // 2]
    assert (pixels[..., :3] == grey[:3]).all(), 'a uniform NV12 gray renders as a uniform gray'
    print(f'{len(tokens)} frames, tokens {tokens[0]}..{tokens[-1]}, all complete: {complete}')
    print(f'last frame read back: {pixels.shape} {pixels.dtype}, gray level {grey[0]}')
```

### What each piece did

- `VKContext(provider)` brought up the device and a render target for the provider. The
  headless provider makes a target with no window behind it; yours will make a
  swapchain. Leaving the `with` block cleaned the context up, and with it the store and
  textures made through it.
- `resource_store(0)` is where the frame's GPU resources for source 0 live, and
  `video_textures('NV12', ...)` is a ring of three frame-sized textures for it.
- The uploader thread asked `acquire_slot` for a slot no frame is still reading, waiting
  up to 0.1 s for a frame to free one, filled it with `upload_into` and handed it over
  with `publish`, all without a lock of its own against the rendering thread.
- The rendering thread built a draw over a pane with `new_draw`, put the textures onto it
  with `emit_video`, here showing only the top-left quarter of the source, and rendered
  it with `draw_frame` every frame, which returned a token per frame; each frame sampled
  the slot published when it was drawn.
- `frame_complete(token)` answered for each token without blocking; `wait_idle` made every
  frame complete.
- `read_pixels()` asked for the pixels of the next frame, and `result()` returned them as
  an array once that frame had completed: the whole target here, a region when asked.

## Your surface provider

A `SurfaceProvider` is how the context learns about your window. Subclass
`WindowedSurfaceProvider`, which already carries the swapchain half of the contract, and
supply:

| Member | What it returns |
|--------|-----------------|
| `provider_instance_extensions` | the instance extensions your window system needs, without `VK_KHR_surface`, which the base adds |
| `provider_ext_funcs` | the names of any extension functions you call through the context's `VKExt`; usually none |
| `create_surface(instance, ext)` | the `VkSurfaceKHR` for your window |
| `get_size()` | the window's size in logical pixels; `scale`, 1.0 unless you override it, is the device pixels per logical pixel the target is built at |
| `poll_events()` | pump your window system; return False when the window should close |
| `cleanup()` | destroy the window |

A windowing library that gives you a surface itself, as GLFW does, needs the raw
instance handle: the binding's handles are cffi pointers, so pass
`int(vk.ffi.cast('uintptr_t', instance))` and wrap the surface it returns with
`vk.ffi.cast('VkSurfaceKHR', value)`. The window must be created for no client API of its
own, since the context creates the swapchain. `HeadlessSurfaceProvider(title, size)` is
the provider to use when there is no window at all.

The renderer's own `X11SurfaceProvider`, `Win32SurfaceProvider` and `MetalSurfaceProvider`
open windows of their own; an application that has a window builds the surface from the
native handle it holds instead. On macOS `display_vk_bindings.Cocoa().create_metal_view(
nswindow)` puts a Metal layer into any NSWindow and returns the layer pointer that
`vkCreateMetalSurfaceEXT` takes; on X11 `VkXlibSurfaceCreateInfoKHR(dpy=display,
window=window)` takes the Display and Window handles as they are; on Windows
`VkWin32SurfaceCreateInfoKHR(hinstance=..., hwnd=hwnd)` takes the HWND with the module
handle `GetModuleHandleW(None)` returns. GLFW exposes all three: `get_cocoa_window`,
`get_x11_display` with `get_x11_window`, and `get_win32_window`.

The base class also lets a provider refuse a GPU that cannot present to its surface, and
name device extensions it needs; the docstrings on `SurfaceProvider` list those hooks.

## The context

```python
ctx = display_vk.VKContext(provider, present_mode='mailbox', device='Intel')
```

`present_mode` is a key of `display_vk.PRESENT_MODES`: `fifo` waits for the display's
refresh, `mailbox` shows the newest frame at the next refresh, `immediate` presents at
once. A surface that cannot present in the mode asked for is refused by name at
construction. `device` chooses the physical device on a host with more than one, by
index into the enumeration order or by a string its name contains; nothing matching is
refused naming what was found. A device the renderer cannot use is refused by name when
the context is created: one below Vulkan 1.1, or below the version an extension
declares, one without a graphics queue, and one without a hardware-native upload path.

The context exposes the handles an application's own Vulkan code needs, as read-only
properties: `instance`, `device`, `gpu`, `queue` (the graphics queue), the
`graphics_queue_family` to record for it, the `render_target` with its `render_pass`,
`extent` and `format`, and the `pipeline_context` pipelines are built against. They
belong to the context and are valid until `cleanup()`.

`submit(infos, fence=None)` runs your own command buffers on the graphics queue under
the same lock `draw_frame` submits with. `wait_idle()` waits for every submitted frame.

## Draws and canvases

Each frame you give `draw_frame` a list of draws, one per source plus any for content
that belongs to the target rather than a source. `new_draw(store, canvas, image=None,
objects=None, layers=None, *, clip=None)` builds one:

- `store` is the source's `resource_store`; a draw's resources, its uploaded frame and
  the buffers your pipelines allocate through `draw.resources`, live there for the life
  of the context.
- `canvas` places the source's image space on the target. `VKCanvas.from_rect(left, top,
  width, height, image_size, target_size)` is a pane at target pixels whose image space
  is `image_size`, scaled uniformly so its width fills the pane; `VKCanvas.full(size)`
  is the whole target, image space being target pixels. `from_rect(...,
  source_rect=(x, y, width, height))` shows that part of image space in the pane
  instead, and may reach outside the image; everything drawn in image space maps
  through it.
- `image`, when given, is staged and uploaded by this frame, into a slot no frame still in
  flight reads, which is how the runtime's own window feeds its sources; a loop with its
  own upload thread leaves it None and uses `emit_video` instead.
- `objects` are drawn with the built-in primitives, and `layers` through their own
  `draw`, as the [Custom Vulkan Rendering](custom-vulkan-rendering.md) guide describes.
- `clip` is a rectangle of the target, `(x, y, width, height)` in its pixels, that
  everything the draw emits is clipped to, your own pipelines' items too, with its edges
  rounded to whole pixels; `draw.clip` gives it back. Give a canvas showing part of its
  image the pane as its clip to show only the pane.

On the draw, `emit_video(textures, rect=None, alpha=1.0, source_rect=None, *,
band=VIDEO)` puts the textures' published frame onto `rect` of the draw's image space, the whole
image at the origin when None. `source_rect` is the part of the source to show, in
source pixels; digital zoom and cropping are that argument. The built-in primitives,
`draw.labelled_box`, `draw.text` and the rest, and `draw.emit` into your own pipelines
work on this draw exactly as they do on the window's.

A draw is a description of a frame, not the frame itself: it can be given to
`draw_frame` again and again, which is how the runtime's window redraws a source between
frames. A draw that shows video textures samples the slot published when each frame is
drawn, so it stands while frames keep arriving and is rebuilt only when what it shows
changes: the pane, the source rectangle, the overlays.

A pipeline of your own that samples video textures, for a thumbnail, a masked tile or a
score, takes them through the draw:

```python
sampled = draw.sample(textures)                    # the same object for the life of the draw
draw.emit('my_thumbnail', (sampled, rect), band=display.Band.HUD)
...
# in the pipeline's flush
vk.vkCmdBindDescriptorSets(cmd, ..., [sampled.descriptor_set], 0, None)
```

`sample(textures)` returns a `SampledTextures` whose `slot` and `descriptor_set` each
frame fills in when it is drawn, as it does for `emit_video`: the frame samples the slot
published then, `acquire_slot` does not hand that slot out until the frame completes,
and what the textures need around the frame, such as an imported frame's ownership
transfers, is recorded for it. Nothing can be sampled from textures nothing has been
published to. In `flush`, `sampled.format_name` is the ring's format and
`sampled.yuv_matrix` the conversion rows of the frame in the slot sampled, None for a
format with none; [Custom Vulkan Rendering](custom-vulkan-rendering.md) lists each
format's planes.

## Video textures from another thread

`video_textures(format_name, width, height, *, slots=FRAMES_IN_FLIGHT)` gives a source a
ring of frames in any format the renderer displays: `'NV12'`, `'I420'`, `'BGR'`,
`'RGBA'` and the rest of the decoded pixel formats. `width` and `height` are ints from 1
to the device's `maxImageDimension2D`, and a size too small for the format's chroma
planes is refused. `slots` is an int from 1; a ring of one slot is filled once, since
nothing else is free while it is published. Three calls fill it, all on the uploading
thread:

- `acquire_slot(timeout=0)` returns a slot no frame is still reading; the published slot
  is never returned, nor is one a frame in flight samples. The context knows which frame
  sampled each slot, so a slot comes back only once that frame has completed. With the
  default `timeout=0` it returns None at once when no slot is free; a positive `timeout`,
  in seconds, waits for a frame to complete and free a slot, and returns None if none
  frees in time; `timeout=None` waits until one is free. A wait is refused with
  `RuntimeError` on the thread that calls `draw_frame`, whose frames are what free a
  slot, so the waiting form belongs on an uploading thread, and a drawing thread that
  uploads too calls it with `timeout=0` and drops the frame on None. Waiting or dropping
  is the caller's pacing policy, not the renderer's.
- `upload_into(slot, image)` copies the frame into the slot. The copy is host-side. An
  image of another format or size is refused.
- `publish(slot)` makes the slot the one the next frame drawn samples, and returns the
  publish's number, counting from 0 on these textures.
- `upload_into` and `publish` take only a slot `acquire_slot` handed out and not yet
  published; any other is refused.

The handshake and the frame's choice of slot are serialized inside the textures, so
neither thread holds a lock of its own. Nothing can be drawn from textures nothing has
been published to: `emit_video` refuses. One thread uploads to a given textures object;
several sources are several objects. Two
slots let the uploader stay one frame ahead of the renderer; three let it run a frame
ahead while the renderer still reads the previous one, which is what an uploader that
never waits wants.

A frame's color range and matrix travel with it. Frames from the runtime's decoder
report both, and the textures convert each frame with the matrix its frame asks for;
a frame that reports neither converts as limited-range BT.601, as the runtime's OpenCL
color conversion does. `yuv_matrix_for(color_range, color_matrix, *, bits=8)` returns the
rows the renderer would use for a frame, for a pipeline of your own that converts YUV it
sampled itself; `bits=10` gives P010's.

## Importing frames

A frame a decoder already holds in dma-bufs is imported, not copied: each plane becomes
an image over the decoder's own memory, and the frame is drawn from there.

```python
frame = display_vk.DmaBufFrame.from_fourcc(
    'NV12', width, height, modifier,
    [display_vk.DmaBufPlane(fd, offset, pitch), display_vk.DmaBufPlane(fd, uv_offset, uv_pitch)],
    color_range=1, hold=decoded_buffer)
textures = ctx.dmabuf_textures('NV12', width, height, slots=3)
slot = textures.acquire_slot(timeout=0.1)          # the same handshake as uploads
if slot is not None:                               # None: no slot freed in time
    textures.upload_into(slot, frame)              # imports, or finds the buffer again
    textures.publish(slot)
```

- `DmaBufFrame` is plain integers and a format name, so any producer can describe a
  frame: the format, or a DRM fourcc through `from_fourcc`, the size, the DRM format
  modifier every plane is laid out with, a `DmaBufPlane` per plane with its file
  descriptor, byte offset and pitch, the color range and matrix, and `hold`, whatever
  keeps the buffers alive. The window builds one itself for an image whose decoder
  publishes a `dmabuf_handle` of the same integers. The frame's owner keeps the
  descriptors open; the importer duplicates what it needs.
- P010, a 10-bit decoder's output with each sample in the high bits of 16, arrives this
  way only: the runtime's images have no P010 format, so `video_textures` refuses it and
  `dmabuf_textures('P010', ...)` takes it, as two planes of 16-bit texels.
- `dmabuf_textures(format, width, height, slots=)` is `video_textures` for imported
  frames: the ring, `acquire_slot`, `upload_into`, `publish` and `emit_video` are the same,
  and the frame's range and matrix select the conversion as they do for uploads. A slot
  keeps its frame's `hold` until the slot is reused, which is after the last frame that
  sampled it has completed, so a decoder's buffer goes back to it exactly when the GPU is
  done with it. A frame of another size, format or plane count is refused.
- A buffer is imported once and found again when the decoder hands it back, by the
  dma-buf's identity rather than the descriptor number, which decoders recycle; a buffer
  written again shows its new content. The imports of buffers no slot shows are kept up
  to a bound and dropped oldest first.
- The modifier is the field to get right: a tiled surface described as linear renders
  garbage without an error anywhere. A modifier is imported only when the device lists it
  for the plane's format and confirms it can import it; any other is refused by name,
  with the modifiers it can. There is no copy fallback; the producer chose the layout and
  the caller decides.
- `frame.layout` says how a frame is laid out, in words, with the modifier by its
  drm_fourcc.h name, which `drm_modifier_name(modifier)` gives on its own; every refusal of
  a frame quotes it. A plane whose rows are longer than its pitch, or that runs past the
  end of its dma-buf with its rows padded as its modifier lays them out, is refused
  before anything is imported. A buffer the driver refuses to import is refused by name
  with the driver's answer.
- Import needs `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`,
  `VK_EXT_image_drm_format_modifier` and `VK_EXT_queue_family_foreign`, enabled when the
  device has them; `capabilities()` lists `dmabuf` when the device a window would use
  has them, the context's `imports_dmabuf` says whether its own device does, and
  `dmabuf_textures` refuses by name when it does not.

On macOS a frame a decoder holds in an IOSurface is imported the same way, through
MoltenVK's `VK_EXT_metal_objects`:

```python
frame = display_vk.IOSurfaceFrame('BGRA', width, height, surface, hold=pixel_buffer)
textures = ctx.iosurface_textures('BGRA', width, height, slots=3)
```

- `IOSurfaceFrame` carries the format, the size, the IOSurfaceRef as a plain integer, as
  `CVPixelBufferGetIOSurface` returns it, the color range and matrix, and `hold`. The
  surface is checked against the frame before the device sees it: its size, its pixel
  format and its plane layout, each mismatch refused by name.
- `iosurface_textures(format, width, height, slots=)` has the ring, the handshake, the
  hold and the cache rules of `dmabuf_textures`: each plane of a surface becomes a Metal
  texture and the image over it, bound once and found again by the surface's IOSurfaceID.
  `IOSURFACE_FORMATS` names the formats a surface is imported as, and the surface pixel
  formats that carry each: `BGRA` from a `'BGRA'` surface, `NV12` from a `'420v'` or
  `'420f'` one. The first frame that samples an imported plane reads one texel of it
  through a transfer first, which is what makes a texture an application imported
  resident for MoltenVK's shaders.
- A slot counts a use of its surface, `IOSurfaceIncrementUseCount`, from when it is
  filled until it is filled again or the textures are cleaned up. A CoreVideo pool checks
  `IOSurfaceIsInUse` before it hands a surface to its decoder again, so the frame a slot
  shows stays as it was published, and the pool grows by the ring's depth. The count
  holds across processes and needs nothing from the producer; `hold` is still what keeps
  a surface alive.
- Import needs `VK_EXT_metal_objects`, enabled when the device has it; `capabilities()`
  lists `iosurface`, the context's `imports_iosurface` says whether its own device has
  it, and `iosurface_textures` refuses by name when it does not. Through the Vulkan
  loader the renderer asks for portability enumeration itself, so MoltenVK is found
  with or without a window.

On Windows a frame a decoder holds in a Direct3D 11 texture is imported through
`VK_KHR_external_memory_win32`:

```python
frame = display_vk.D3D11Frame('BGRA', width, height, handle, slice=layer, hold=texture)
textures = ctx.d3d11_textures('BGRA', width, height, slots=3)
```

- `D3D11Frame` carries the format, the size, the texture's shared handle as a plain
  integer, whether it is a KMT handle, the array layer the frame is, the keyed mutex keys
  when the texture has one, the color range and matrix, and `hold`. The handle is an NT
  handle from `IDXGIResource1::CreateSharedHandle` for a texture created with
  `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` together with `_SHARED` or `_SHARED_KEYEDMUTEX`,
  or, with `kmt=True`, the handle `IDXGIResource::GetSharedHandle` returns for a texture
  created with `_SHARED` or `_SHARED_KEYEDMUTEX`. A texture created without a sharing
  flag cannot be shared afterwards.
- `d3d11_textures(format, width, height, slots=)` has the ring, the handshake, the hold
  and the cache rules of `dmabuf_textures`. The texture behind a handle becomes one image
  over its own memory, every layer of it, and the frame's layer a view per plane; it is
  found again by the handle the producer hands over, so hand over the same handle for
  every frame of a texture and keep it open while you do. `D3D11_FORMATS` names the
  formats a texture is imported as, `BGRA`, `RGBA` and `NV12`, each with the DXGI format
  it must be a texture of; an NV12 texture is a `DXGI_FORMAT_NV12` one, sampled through a
  view per plane. An NV12 import is refused over 2048 pixels in either dimension, past
  which a driver can lay the planes out unlike the D3D11 texture. Convert larger frames
  to BGRA or RGBA on the GPU, for example with the D3D11 video processor
  (`ID3D11VideoContext::VideoProcessorBlt`) into a shared texture, and import that as
  `BGRA` or `RGBA`: the frame stays on the GPU, at 4 bytes a pixel instead of 1.5.
  The texture is described through its handle before it is imported and
  checked against the frame, its size, format, layer count, sample count and sharing
  flags, each mismatch refused by name; the driver itself does not check a description
  against the texture, and imports a wrong one without an error. A texture the driver
  refuses to import is refused by name with the driver's answer.
- A texture created with a keyed mutex is handed over with its keys, `(acquire, release)`:
  the producer writes the texture while it holds the mutex, releases it with the acquire
  key, and hands the frame over; the first frame that samples the slot acquires the
  mutex with that key and releases it with the release key once its commands complete.
  Later frames sampling the same slot do not touch the mutex, so `AcquireSync` with the
  release key succeeds while they may still sample it; the hold, not the mutex, says when
  the producer may write the texture again. The acquire waits at most
  `KEYED_MUTEX_TIMEOUT_MS` inside `draw_frame`; a mutex not released by then refuses the
  frame by name, nothing is drawn, the reads it carried are canceled, the acquire is
  left for the next frame that samples the slot, and the context draws on. A D3D11 write
  into a keyed-mutex texture made without holding the mutex is dropped silently.
- `device_luid` on the context is the adapter the device is on, as DXGI names it: a
  producer creates its D3D11 device on that adapter, since a texture of another cannot be
  opened here. Import needs `VK_KHR_external_memory_win32`, and the keyed mutex
  `VK_KHR_win32_keyed_mutex`, enabled when the device has them; `capabilities()` lists
  `d3d11`, the context's `imports_d3d11` says whether its own device has it, and
  `d3d11_textures` refuses by name when it does not.

> [!NOTE]
> Every frame that samples an imported slot acquires its images from the foreign owner
> before the render pass and releases them after it, a barrier pair per slot per frame.
> Sampling speed follows the layout the producer chose: on an integrated GPU, frames in
> the tiling its own decoder produces drew faster than the same pixels uploaded, since
> nothing is copied, while linear frames drew about three times slower than either. The
> consumer's hold is `slots` buffers deep, so the decoder's pool has to be deeper than
> that or it runs dry while the GPU still reads. The Khronos validation layer is known to
> crash on images with DRM format modifiers bound to imported memory, so this path is
> checked by rendering and reading back, not under the layer.

## Offscreen targets

A frame can render into images you sample afterwards as well as into the window: your
own final pass then composites them, with your letterbox, transition or grade, and an
intermediate image such as a coverage mask, a crop or its score is drawn the same way.
Each is a pass of the frame, in the frame's own submission:

```python
offscreen = ctx.offscreen_target(1920, 1080)          # the window's format, 3 images
final = ctx.new_draw(store, display_vk.VKCanvas.full(window_size))
final.emit('my_final_pass', offscreen.sampler_descriptor(offscreen.next_image),
           band=display.Band.HUD)
ctx.draw_frame([final], passes=[(offscreen, composite_draws)])  # one submission, one token
```

- `offscreen_target(width, height, *, image_count=None, format=None)` makes a target on the
  same device. `width` and `height` are ints from 1 to the device's `maxImageDimension2D`.
  `image_count`, an int from 1, defaults to one more than the frames in flight, so an
  image can be read while the next two are rendered, and `format` to the window's. A
  format is accepted when the device both renders to it and samples it, and refused by
  name otherwise; pipelines are built once per format, so a single-channel mask target or
  a float target takes the same pipeline names. The renderer's own drawing, through the
  built-in pipelines, blends, so it is refused on a format the device cannot blend, such
  as `VK_FORMAT_R32_UINT`; a pipeline of your own built with `blend='none'` draws there.
- `passes` on `draw_frame` are `(target, draws)` pairs rendered first, in order, before
  the frame's own `draws`: one fence wait, one token and one set of metrics for the whole
  frame, however many passes it has. What a pass renders is visible to every pass after
  it, to the frame's reads and to later frames on the queue, so the final pass samples
  the composite with no wait. The window can only be the frame's own target, since it is
  presented; the frame's own target can be an offscreen one too, for a frame with no
  window.
- Each render into a target takes its next image: `next_image` names it before the
  frame, and each further pass into the same target in the frame takes the image after.
  The frame signals `offscreen.timeline`, a timeline semaphore, once, with
  `signalled_value`, which counts the renders into the target. `completed_value()` reads
  how far the GPU has got; `wait_value(value, timeout=None)` blocks the calling thread
  until it gets there, for at most `timeout` seconds, None waiting as long as it takes,
  and raises `TimeoutError` when the wait runs out.
- `draw_frame(draws, target=offscreen)` renders a frame into the target alone, with the
  same rules.
- `sampler_descriptor(index)` is a descriptor set that samples image `index`, compatible
  with a pipeline built on `image_sampler_layout(1)`, so your final pass needs no
  descriptor code of its own; `images` and `views` are there for a pass that does.
- `wait=` on `draw_frame` makes a frame's submit wait on a semaphore you name before the
  frame reads or writes any image: its fragment shaders, its color output and its
  transfers. A binary semaphore or a `(timeline, value)` pair is accepted, which is how a
  frame another Vulkan pipeline or another queue wrote arrives.
- `release_target(target)` gives a target back before `cleanup()`. It returns at once:
  frames already submitted render into and sample the target as they were recorded to,
  and its images, timeline and sampler sets go once they complete. Reads pending on it are
  canceled, and from then on it is refused wherever a target is taken.

The ring is reused in order, so image `i` is rendered into again `image_count` renders
later. Sample it before then, or hand the context a wait of your own so the next
render into that image waits for your read.

## Reading pixels back

The pixels of a frame come back to the host through a read you request before the
frame, of the whole target or of a region of it:

```python
read = ctx.read_pixels(offscreen, rect=(x, y, w, h))   # the next frame into offscreen
ctx.draw_frame(draws, target=offscreen)                # the copy rides in this frame
...                                                    # later, from any thread
if read.ready:                                         # never blocks
    pixels = read.result()                             # (h, w, 4) uint8, top-down
```

- `read_pixels(target=None, rect=None)` registers a read of the next frame `draw_frame`
  renders into `target`, the window's when None. `rect` is `(left, top, width, height)`
  in the target's pixels, the whole target when None; a rect outside it is refused.
  The request can come from any thread, and the copy is recorded after that frame's
  draws, so it sees everything the frame drew.
- The `Readback` returned has `ready`, true once the frame has completed on the GPU,
  `token`, that frame's token, and `result(timeout=None)`, which returns the pixels and
  waits for the frame if it has to. Polling `ready` and collecting a frame or two later
  never waits; `result()` straight after `draw_frame` is the form for an occasional read,
  since it holds the calling thread until the GPU has finished that frame. `timeout` is in
  seconds and covers the whole wait; `TimeoutError` says it ran out. On a thread other
  than the drawing one, `result` first waits, within `timeout`, for a frame to be
  submitted with the read, then for that frame. On the drawing thread a read no frame
  has carried yet raises `RuntimeError` rather than waiting forever.
- The array's dtype and channel count follow the target's format, and the channels come
  in the format's own order: the window's target gives uint8 BGRA, a float target gives
  float32. Rows run top-down. Formats with no array form are refused by name.
- The host memory a read lands in is pooled, so a read of the same rect every frame
  allocates once; `result` copies the pixels out and hands the memory back, and a read
  dropped unread gives its memory back once its frame completes.
- A read outlives the context: after `cleanup()` it still holds the pixels of a frame
  that completed before it, and a read whose frame never did says it was canceled.

> [!NOTE]
> A readback is a copy of the region through the graphics queue, so it lengthens the
> frame it rides in by the time the copy takes, and a frame that requests no read pays
> nothing. The copy is bandwidth: on an integrated GPU with unified memory it ran at
> about 6 GiB/s, so a 256x256 region cost 50 us while a whole 1080p frame cost 1.4 ms,
> a 4K frame 5 ms and an 8K frame 21 ms of GPU time each; on a discrete GPU the copy
> crosses PCIe instead. Read the region you need, collect it a frame later, and keep
> the blocking form for reads that happen now and then. Pulling whole frames off the
> GPU every frame at 4K and above is a bandwidth problem no API changes; frames that
> must reach the host at that rate are better exported through dma-buf or captured in
> hardware.

## Resizing a target

A target is rebuilt for a new size in place, and everything built against it carries
on:

```python
ctx.resize_target(width, height)                       # the window's target
ctx.resize_target(width, height, target=offscreen)     # one of yours
```

- `resize_target(width, height, target=None)` recreates the target's images, views and
  framebuffers at the new size. The window's target first waits for every frame in
  flight, and its frame semaphores start afresh with its swapchain. An offscreen target
  is rebuilt at once: frames already submitted keep the images they were recorded with,
  which go once those frames complete. The render pass stays either way, so every
  pipeline stays built. Call it from the thread that calls `draw_frame`, when your
  window system tells you the framebuffer size changed; from another thread it raises
  `RuntimeError`.
- `width` and `height` are ints from 1 to the device's `maxImageDimension2D`, so a 0 size
  is refused. A minimized GLFW window reports 0x0: leave the target as it is until the
  window is restored. An offscreen target that fails to rebuild keeps its old images. The
  window's target keeps its swapchain when the surface refuses the rebuild; a swapchain
  that fails to build after that is built again by the next `draw_frame`.
- A windowed surface that reports its own size, as X11, Win32 and Cocoa surfaces do,
  keeps it whatever `width` and `height` say: the swapchain follows the window. A
  headless target takes the size asked for.
- An offscreen target keeps its image count, its timeline and the timeline's value, and
  its place in the ring, so the image the next frame renders into is still the one
  `next_image` names. Its sampler descriptor sets are new, over the new images: take them
  again from `sampler_descriptor`.
- A read pending on the target is canceled: `ready` is true at once and `result`
  raises, saying the target was recreated. Request the read again for the frame you
  want.
- Tokens carry on: the next `draw_frame` returns the token after the last, and
  `frame_complete` answers for frames before the resize as it did.

Canvases are yours: a `VKCanvas` is made for a target size, so make new ones for the new
size, along with anything else of yours that was sized to the target.

The window target also recovers on its own. When the surface refuses an image because
its swapchain no longer fits, the swapchain is rebuilt at the provider's size and the
frame drawn again, inside that `draw_frame`; when presentation reports the same, or the
surface still presents but reports the swapchain suboptimal, the frame completes and
the next `draw_frame` rebuilds first. Your `get_size()` times your `scale` is what the
rebuild asks for, so keep both current. A surface that refuses again straight after a rebuild raises out of
`draw_frame`.

## Pipelines and resources

Your own pipelines register with `register_pipeline`, are built against the
`PipelineContext` and draw from `flush`, as the custom-rendering guide describes; the
same `graphics_pipeline`, `push_buffer`, `VertexBuffer` and `GpuResource` contracts
apply. A loop of your own reaches them through `ctx.pipeline_context`, the
`PipelineContext` of the window's format. Three things it tends to need beyond that:

- `ctx.pipeline_context.graphics_pipeline(..., blend='additive', blend_equation='max')`:
  `blend` is `'alpha'`, `'premultiplied'`, `'additive'` or `'none'`, and
  `blend_equation` is `'add'`, the default, `'max'`, which keeps the brighter of source
  and destination, or `'min'`, the darker. Vulkan ignores the blend factors under max and
  min, so `blend='additive', blend_equation='max'` is the coverage mask pass.
- `ctx.pipeline_context.descriptor_set_layout(bindings)` builds a layout from `(binding,
  descriptor_type, stage_flags)` tuples, or from ready `VkDescriptorSetLayoutBinding`
  structs; a pipeline may take several layouts, one per set.
- `UniformBuffer(device, gpu, size, layout, *, slots=FRAMES_IN_FLIGHT)` is a uniform buffer
  with a region per frame in flight and a descriptor set per region. Write it from
  `flush` with `write(data, offset=0)` and bind `descriptor_set`; the renderer's
  `reset_frame` moved it to a fresh region before `flush` ran, so the write never
  touches a region a frame in flight still reads. A region holds one frame: every flush
  that writes the buffer in a frame writes the same region, and the GPU reads what the
  last one wrote. A pipeline drawn more than once in a frame with different values, in
  two bands or two passes, gives each its own offset, or each draw its own store.
- `VertexBuffer` keeps a region per frame in flight in the same way, and `append` returns
  the first vertex's index in the whole buffer: bind the buffer at offset 0 and draw from
  that vertex, or bind at that vertex times its size.

### Shaders as SPIR-V

`Shader(source, stage)` is GLSL compiled by glslang the first time something is emitted
into the pipeline. Anything that ships compiles ahead instead and hands the pipeline
SPIR-V:

```python
layout, pipeline = ctx.pipeline_context.graphics_pipeline(
    vert=display_vk.SpirV(VERT_SPV),                 # entry point 'main'
    frag=display_vk.SpirV(FRAG_SPV, entry='fs_main'),
    ...)
```

- `SpirV(code, entry='main')` is accepted wherever a `Shader` is; plain bytes mean
  `SpirV(code)`. glslang and glslc emit an entry point called `main`; SPIR-V from dxc,
  Slang or rust-gpu names its own, and `entry` is that name.
- The module is checked before it reaches the driver, and refused by name for the stage
  it was given for: a wrong or byte-swapped magic word, a length that is not whole
  words, a SPIR-V version above what the device accepts, or no entry point of that name
  for the stage. Specialization constants keep the defaults the module declares; a
  variant is another module, or a push constant.
- `PipelineContext.spirv_version` is the highest SPIR-V version the device accepts:
  1.3 on a Vulkan 1.1 device, 1.4 when it offers `VK_KHR_spirv_1_4`, 1.5 at 1.2 and 1.6
  at 1.3. Compile for it: `glslang -V --target-env vulkan1.1 shader.frag -o shader.spv`,
  or `glslc --target-env=vulkan1.1`, `dxc -spirv -fspv-target-env=vulkan1.1`, `slangc
  -target spirv`.
- `PipelineContext.blendable` says whether the device blends `PipelineContext.target_format`,
  the format the pipeline draws into. Where it is False, a blend other than `'none'` is
  refused, so a pipeline meant for any target chooses its blend from it.
- The SPIR-V has to match the layout the pipeline is built with: descriptor sets and
  bindings from the layouts passed, a push constant block no larger than
  `push_constant_size` in the stages named, vertex input locations from
  `vertex_attributes`, and one color output at location 0.
- glslang stays a runtime requirement of the renderer, whose own shaders are GLSL. The
  renderer runs `AX_GLSLANG` when it is set, else the first of `glslang` and
  `glslangValidator` that runs from `PATH`, then from the Vulkan SDK's `bin` directory
  under `VULKAN_SDK`. [Install a GLSL compiler](../user-guides/windows-setup.md#4c-install-a-glsl-compiler-for-the-vulkan-renderer)
  has the full lookup order and the Windows rules.

A pipeline must not keep the size of a target: `PipelineContext.extent` is the size of
the target the format's pipelines were first built for, and a target is resized without
rebuilding them. A pipeline that needs the size of the target it draws into, to scale
`gl_FragCoord` for instance, takes it from its items, which the code that emits them
sizes to the target of that frame.

Every `GpuResource` in a draw's store sees the frame in this order: `upload(slot)` once
the slot's previous frame has been waited for, `prepare(cmd)` before the frame's passes,
`reset_frame()` as they are about to begin, your pipelines' `flush(cmd, ...)` inside
them, and `finish(cmd)` after the last has ended, for work such as copies out of a
target. A store that several draws of a frame share, in one pass or several, sees each
hook once.

## Threads and lifetimes

- One thread draws: the first to call `draw_frame`. `draw_frame`, `resize_target` and
  `wait_idle` from another thread raise `RuntimeError`. `submit`, `frame_complete`,
  `read_pixels`, `frames_completed` and the handle properties may be used from any
  thread.
- One thread uploads to a given textures object.
- `draw_frame` returns a monotonic token. `frames_completed` is the highest token every
  frame up to which has finished; `frame_complete(token)` answers for one token without
  blocking, and False for a frame not yet submitted.
- Both read a counter that only the drawing thread moves, in `draw_frame` and
  `wait_idle`. Any other thread reads it and touches no fence. A frame that has finished
  reads as complete from the next `draw_frame` on.
- `cleanup()` waits for the device, then releases the context and every textures object
  and resource store made through it that has not been cleaned up already, so their own
  `cleanup` is not needed. A second `cleanup()` does nothing; every other call on a
  cleaned-up context raises `RuntimeError`, as does the `cleanup()` of textures the
  context released. Used as a context manager, as the hello world does, the context is
  cleaned up on leaving the block. Handles from the properties are invalid after that,
  so destroy a pipeline you built yourself outside `register_pipeline` before it.
- `ImageTextures.cleanup()` while a frame still samples the textures releases them once
  that frame completes.
- An exception in a pipeline's `flush` or a resource hook, or a keyed mutex not released
  in time, propagates out of `draw_frame` to your loop, and the frame is not drawn. The
  prepare and finish commands its resources recorded still run, every target it would
  have rendered into signals its timeline, a window image it acquired is presented, the
  reads it carried are canceled, and the context draws on.

## Instrumentation

A context measures what it is asked to and nothing else:

```python
inst = display_vk.Instrumentation(gpu_timing=True, cpu_timing=True, messages=True)
ctx = display_vk.VKContext(provider, instrumentation=inst)
...
with ctx.section('decode'):                  # a block of your own, into the next frame's metrics
    frame = decoder.next()
ctx.draw_frame(draws)
m = ctx.metrics                              # the last completed frame, usually one behind
m.gpu_us, m.by_pipeline                      # GPU time of the frame, and summed per pipeline name
m.cpu_us                                     # {'decode': ..., 'wait': ..., 'upload': ..., 'record': ..., 'submit': ...}
m.messages                                   # (severity, id, text, token, pipeline) of this frame
m.submitted_ns, m.gpu_start_ns, m.gpu_end_ns # on the host clock, where the device pairs its own
m.first_sampled                              # (textures, number) of each publish this frame sampled first
```

- `Instrumentation` is what to collect, all off by default. A context built without one
  keeps no query pools, no message sink and no timers, and pays nothing per frame.
  `gpu_timing` writes a timestamp pair around every batch flush and around the frame;
  `cpu_timing` times the frame's own sections and your `section` blocks; `messages`
  collects the debug messenger's output, turning on the validation layer where it is
  installed; `labels` wraps each batch in a debug label a frame debugger shows by pipeline
  name. `max_batches` bounds the timestamps a frame can take: beyond it, batches draw
  untimed and the record says `truncated`.
- `FrameMetrics` is one completed frame. A frame's timestamps can only be read once its
  fence has signaled, so `draw_frame` publishes every completed frame before it records
  the next one and `wait_idle` publishes whatever is still out; expect the frame before the
  one you just drew. `by_pipeline` sums the batches by pipeline name, so an application
  whose pipelines are named after its stages reads its stage timers there. Each batch is
  a `BatchTime` of its pipeline, source, microseconds and `pass_index`, the passes in
  order and then the frame's own.
- `cpu_us` holds the frame's `wait` on its slot, `upload`, `record` and `submit`, and every
  `section` block that ran since the previous frame's `draw_frame` began. Blocks that run
  inside `draw_frame`, such as a pipeline's `flush`, land in the frame being drawn.
- `messages` are the frame's records from the messenger. Each carries the `token` of the
  frame being drawn on the thread it arrived on, and the `pipeline` whose batch was
  flushing, or else the innermost debug label it names, which with `labels` on names a
  pipeline for a message found at submit too. Messages from other threads, or between
  frames, go with the next metrics published. Each is reported once, and they still go
  to the log as well.
- `first_sampled` pairs a ring with the number `publish` returned for each publish the
  frame was the first to sample: the frame whose draws chose that slot, never one drawn
  after the publish that did not sample the ring. A refused frame samples none, and a
  publish replaced before any frame sampled it is in none. Keep a stamp of your own by
  that number, and that frame's `gpu_end_ns` is when the publish was first drawn, on the
  same clock.

With `gpu_timing` on, a device that offers `VK_KHR_calibrated_timestamps` or
`VK_EXT_calibrated_timestamps` pairs its timestamp clock with a host clock when the
context is made, and each frame's metrics place its GPU times on that clock:

```python
calibration = ctx.calibrate()                # again after a sleep, and over a long run
stamp = calibration.now()                    # the host clock, for stamps of your own
waited = m.gpu_start_ns - m.submitted_ns     # the time the frame waited in the queue
```

- `submitted_ns`, `gpu_start_ns` and `gpu_end_ns` are when the frame was submitted, and
  when the GPU started and finished it, and each batch has its `start_ns`, all in
  nanoseconds on the host clock `Calibration.host_clock` names: `CLOCK_MONOTONIC` where
  the device offers it, which is `time.monotonic_ns()` on Linux, then
  `CLOCK_MONOTONIC_RAW`, and on Windows `QueryPerformanceCounter`, which is
  `time.perf_counter_ns()`. `Calibration.now()` reads it, and `host_time(ticks)` places a
  device timestamp of your own on it.
- `calibrate()` reads both clocks again and the frames published after use the new pair;
  call it after the system has slept, and now and then over a long run. `deviation_ns` is
  how far apart the two readings may be. A device without either extension leaves the
  fields None and refuses `calibrate` by name.

The window uses the same instruments through `AXELERA_VULKAN_DEBUG`: `1` collects
messages, as it always validated, and `2` also times the frames and logs one metrics line
per frame at debug level.

## Performance

- Upload when a frame changes, not when a frame is drawn: an uploader thread at the
  source's rate and a renderer at the display's rate is the shape the API is built for.
- Reuse a draw until its content changes. Building the draw is where the Python cost of
  the built-in primitives sits, about thirty microseconds a labeled box; rendering a
  built draw costs a fraction of a millisecond.
- Pack your geometry as float32 arrays and append it in one call; ship SPIR-V rather
  than GLSL for anything that ships, as `SpirV` under "Shaders as SPIR-V" describes.
- Prefer `mailbox` over `fifo` when your loop paces itself; `fifo` blocks in the acquire
  until the display releases an image.
- Render the small images a frame needs, crops, their scores, masks, as passes of that
  frame rather than as frames of their own: each frame waits on a fence and makes a
  submission, a pass does neither. A target kept at the largest size it is drawn at,
  drawn into through a `from_rect` pane and read back by rect, costs no allocation when
  the size it is drawn at changes.

## Where to look next

The docstrings in `axelera.runtime.display_vk` are the reference: `VKContext`,
`SurfaceProvider`, `HeadlessRenderTarget`, `ImageTextures`, `VKDraw`, `SampledTextures`,
`VKCanvas`, `Readback`, `DmaBufFrame`, `Instrumentation`, `FrameMetrics`, `Calibration`,
`PipelineContext`, `SpirV`, `UniformBuffer` and `GpuResource` each state the contract
this page describes.

## Running from a source checkout

The renderer is Python over the `vulkan` package and imports none of runtime2's compiled
modules, so on a platform with no runtime2 wheel it runs from a checkout of this
repository:

```bash
pip install "vulkan>=1.3,<2" numpy psutil pillow
export PYTHONPATH=/path/to/checkout/axelera_runtime2/python
```

with a Vulkan loader, a driver and `glslang` installed as the renderer's requirements
say. Import from `axelera.runtime2`, since the `axelera.runtime` facade comes with the
runtime. On macOS the three come from Homebrew, `brew install molten-vk vulkan-loader
glslang`. The `vulkan` package opens the loader by its bare file name, `libvulkan.dylib`,
which dyld finds where Homebrew installs it; for a loader installed elsewhere,
`export DYLD_FALLBACK_LIBRARY_PATH` to the directory it is in.
