---
title: "Custom Vulkan Rendering"
---
# Custom Vulkan Rendering

The Vulkan renderer draws your video and the SDK's own overlays, and it is open: an
application can put its own content into the same frame, up to and including its own
GLSL shaders running inside the renderer's render pass.

There are four seams. Each one costs more than the one above it and gives you more:

| Seam | What it is | Where it works |
|------|------------|----------------|
| [Drawable](#drawables-content-for-one-frame) | an object with a `draw(draw)` method, pushed with the frame it belongs to | every renderer |
| [Layer](#layers-content-that-outlives-a-frame) | content that outlives the frame it was added on, and fades in and out | every renderer except `null` |
| [Pipeline](#your-own-graphics-pipeline) | your own Vulkan graphics pipeline, fed with geometry by `emit` | Vulkan |
| [UserExtension](#extensions-joining-every-frame) | code that joins every frame of a window, and can turn on the Vulkan device features it needs | Vulkan |

A drawable using the built-in primitives is portable across renderers and needs no
Vulkan at all. Reach for a pipeline when the primitives cannot express what you want,
or when the work belongs on the GPU. An application that owns its window and render
loop, rather than pushing frames at a window the runtime owns, drives the renderer
directly instead: see [Driving the Vulkan Renderer](driving-the-vulkan-renderer.md).
To show a pipeline's results without content of your own, and to choose a renderer, start
with [Displaying Results](pipeline-builder/display.md).

Everything on this page is reached through two modules:

```python
from axelera.runtime import display, display_vk
```

`display` is renderer-neutral: the app, the window, the drawing primitives, bands and
layers. `display_vk` is the Vulkan renderer, and importing it opens the Vulkan loader,
so import it only in an application that means to use Vulkan.

---

## Hello world

A meter of your own, drawn over the video by your own pipeline. It is a complete
program: no model, no AIPU, no video file.

```python
#!/usr/bin/env python3
"""A confidence meter of your own, drawn over the video by your own Vulkan pipeline."""
import time

import numpy as np
import vulkan as vk

from axelera.runtime import display, display_vk

VERT = """\
#version 450
layout(location = 0) in vec2 pos;
layout(push_constant) uniform Push { vec4 colour; } push;
layout(location = 0) out vec4 fragColour;

void main() {
    fragColour = push.colour;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

FRAG = """\
#version 450
layout(location = 0) in vec4 fragColour;
layout(location = 0) out vec4 outColour;

void main() { outColour = fragColour; }
"""


class MeterPipeline(display_vk.Pipeline):
    """Draws every meter emitted this frame as one triangle list."""

    def __init__(self, ctx):
        self._device = ctx.device
        self._push = ctx.push_buffer(16)
        self._layout, self._pipeline = ctx.graphics_pipeline(
            vert=display_vk.Shader(VERT, 'vert'),
            frag=display_vk.Shader(FRAG, 'frag'),
            vertex_bindings=[
                vk.VkVertexInputBindingDescription(
                    binding=0, stride=8, inputRate=vk.VK_VERTEX_INPUT_RATE_VERTEX
                )
            ],
            vertex_attributes=[
                vk.VkVertexInputAttributeDescription(
                    location=0, binding=0, format=vk.VK_FORMAT_R32G32_SFLOAT, offset=0
                )
            ],
            push_constant_size=16,
        )

    def flush(self, cmd, items, resources, device, gpu):
        buffer = resources.get_or_create(
            'meter_vertices',
            lambda: display_vk.VertexBuffer(device, gpu, bytes_per_vertex=8),
        )
        first_vertex, count = buffer.append([xy for item in items for xy in item])
        if count == 0:
            return
        vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_GRAPHICS, self._pipeline)
        vk.vkCmdBindVertexBuffers(cmd, 0, 1, [buffer.buffer], [0])
        self._push.pack('4f', 0.2, 0.85, 1.0, 0.8)
        self._push.push(cmd, self._layout, vk.VK_SHADER_STAGE_VERTEX_BIT)
        vk.vkCmdDraw(cmd, count, 1, first_vertex, 0)

    def cleanup(self):
        vk.vkDestroyPipeline(self._device, self._pipeline, None)
        vk.vkDestroyPipelineLayout(self._device, self._layout, None)


display_vk.register_pipeline('hello_meter', MeterPipeline)


class Meter:
    """A drawable: pushed with the frame it belongs to, asked to draw itself."""

    def __init__(self):
        self.value = 0.0

    def draw(self, draw):
        width, height = draw.image_size
        left, top, bottom = 20, height - 50, height - 20
        right = left + int((width - 40) * self.value)
        x0, y0 = draw.to_ndc((left, top))
        x1, y1 = draw.to_ndc((right, bottom))
        draw.emit(
            'hello_meter',
            [x0, y0, x1, y0, x1, y1, x0, y0, x1, y1, x0, y1],
            band=display.Band.VIDEO + 50,
        )
        draw.text((left, top - 28), f'{self.value:.0%}', (255, 255, 255, 255))


frame = np.zeros((360, 640, 3), dtype=np.uint8)
meter = Meter()
with display.App(renderer='vulkan') as app:
    window = app.create_window('hello vulkan', (640, 360))
    for n in range(300):
        if window.is_closed:
            break
        meter.value = (n % 100) / 100
        window(frame, meter)
        time.sleep(1 / 30)
```

Run it with the environment activated and `DISPLAY` set:

```bash
export DISPLAY=:0.0
python hello_vulkan.py
```

You get a window with a black frame, a cyan bar filling from the left, and the
percentage above it in the renderer's own text. Unset `DISPLAY` and it renders the same
frames offscreen, which is how the renderer runs headless.

### What each piece did

**The shaders** are ordinary GLSL. The vertex shader reads a `vec2` per vertex and
writes `gl_Position`, which is in normalized device coordinates, and the color arrives
as a push constant so one draw call can be recoloured without touching the geometry.

**`MeterPipeline.__init__`** is called once per window, the first time something is
emitted into `hello_meter`, with a [`PipelineContext`](#your-own-graphics-pipeline)
carrying the device and the render pass. `ctx.graphics_pipeline` builds the pipeline
against that render pass. `ctx.push_buffer(16)` gives it a staging buffer for its
16 bytes of push constants, built once and reused for the life of the window.

**`flush`** is called once a frame with every item emitted into this pipeline, inside
the frame's render pass, with the viewport and scissor already covering the target. It
binds its own pipeline, packs this frame's vertices into a buffer the
[resource store](#resources-that-outlive-a-frame) keeps, and records one draw call.
`cleanup` destroys what it created, once, at teardown.

**`register_pipeline`** gives the pipeline a name that `emit` can reach. Registration is
process-wide and happens at import, before any window exists.

**`Meter`** is a drawable: it has a `draw` method and is pushed with the frame, and the
renderer calls it. Nothing registers it. It uses `draw.text`, which every renderer
implements, and `draw.emit`, which only the Vulkan renderer has.

**`draw.to_ndc`** turns a pixel position in the video frame into the space the vertex
shader writes to. **`band=display.Band.VIDEO + 50`** puts the bar above the video and
below everything else.

---

## Asking what a renderer can do

An extension has to know what it is building against before it commits to it.
`display.capabilities()` answers without creating a window:

```python
caps = display.capabilities('vulkan')   # or 'auto', 'opencv', 'console', 'none'
if 'pipelines' not in caps.features:
    ...
```

| Field | What it says |
|-------|--------------|
| `renderer` | which renderer this describes: `vulkan`, `opencv`, `console`, `iterm2` or `null` |
| `can_present` | whether it can put a window in front of someone here and now |
| `headless` | whether it renders with no display at all |
| `features` | what it supports, as a set of names |
| `upload_path` | how frames reach the GPU, where that is a choice: `host_copy` or `unified` |
| `max_texture_size` | the largest frame the device can sample |

The feature names, and who has them:

| Feature | Meaning | vulkan | opencv | console | null |
|---------|---------|:------:|:------:|:-------:|:----:|
| `bands` | published draw order | yes | yes | yes | no |
| `layers` | your own `Layer` subclass draws | yes | yes | yes | no |
| `pipelines` | your own graphics pipeline | yes | no | no | no |
| `extensions` | accepts a `UserExtension` | yes | no | no | no |
| `passes` | an extension's own offscreen passes in a window's frame | yes | no | no | no |
| `present_pass` | an extension's effect over a window's finished frame | yes | no | no | no |
| `readback` | frames read back on request, with `read_frame` and `render` | yes | yes | yes | no |
| `source_rect` | a stream shows part of its frame, see [Showing part of a source](#showing-part-of-a-source) | yes | yes | yes | no |
| `layout` | a window takes a `display.Layout` and maps its points back, see [Layout](#layout) | yes | yes | yes | no |
| `resize` | a window or surface takes a size at runtime, see [Resizing](#resizing) | yes | yes | no | no |
| `input` | a window reports pointer, scroll and key events and takes a key table, see [Input](#input) | where it presents | no | no | no |
| `hit_test` | a window or surface says what a point hits, from the claims of what it drew, see [Hit-testing](#hit-testing) | yes | no | no | no |
| `dmabuf` | the device imports frames held in dma-bufs, `VKContext.dmabuf_textures` | where the device has it | no | no | no |
| `iosurface` | the device imports frames held in IOSurfaces, `VKContext.iosurface_textures` | where the device has it | no | no | no |
| `d3d11` | the device imports frames held in D3D11 textures, `VKContext.d3d11_textures` | where the device has it | no | no | no |

Only names listed here exist. A name absent from every renderer is a feature the
framework does not have yet, not a feature that renderer lacks.

`capabilities()` is cached, because answering for Vulkan builds and tears down a Vulkan
instance. Call `display.capabilities.cache_clear()` to ask again.

---

## Render order: bands

Every drawing call takes a `band`, and higher bands draw on top:

```python
class Band(enum.IntEnum):
    VIDEO = 100     # decoded frames
    OVERLAY = 300   # boxes, keypoints, masks, labels - the default
    HUD = 500       # speedometers and other framework instrumentation
    LAYER = 700     # layer content
    CHROME = 900    # title bar, window furniture
```

The gaps are the point. `Band.VIDEO + 50` is above the video and below the overlay, so
the hello-world meter sits under the detection boxes without needing to know anything
about them. Use 1 to 999; 0 and 1000 upwards are reserved.

A band is the unit of ordering. Within one band, pipelines flush in the order each was
first used that frame, and every item for a pipeline goes over as a single batch, so
content that must sit above other content belongs in a band above it rather than later
in the same one.

---

## Drawables: content for one frame

A drawable is any object with a `draw(self, draw)` method. Push it with the image it
belongs to and the renderer calls it:

```python
window(frame, my_drawable)
window(frame, [boxes, meter, my_drawable])   # nested lists and tuples are traversed
```

`draw` is a `display.Draw`. Its primitives - `text`, `rectangle`, `polylines`,
`keypoint`, `labelled_box`, `labelled_polygon`, `segmentation_mask`, `trajectory` - mean
the same thing on every renderer that draws, take pixel coordinates in the video frame,
and each take a `band`.
`draw.textsize(text, font)` measures text before you place it.

`draw()` runs on the render thread, once per frame, while the objects it holds may still
pin decoder or inference buffers, so it is not the place for anything slow. An exception
raised inside it is not swallowed: it stops the render thread and is re-raised from
`App.__exit__`.

Nested lists, tuples and namedtuples are traversed. Mappings are not, so a mapping has
to be drawable itself.

---

## Layers: content that outlives a frame

A drawable lives for one frame. A layer is added once and drawn every frame until it is
removed, with fade-in and fade-out handled for you. The built-in layers are added
through `window.text(...)`, `window.image(...)` and `window.rectangle(...)`.

For something the built-in layers do not cover, subclass `display.Layer`:

```python
import dataclasses

@dataclasses.dataclass   # Layer is a dataclass, so a subclass adding fields is one too
class Badge(display.Layer):
    text: str

    def draw(self, draw):
        x, y = self.position.as_px(draw.image_size)
        text_width, text_height = draw.textsize(self.text)
        if self.anchor_x == 'right':
            x -= text_width
        elif self.anchor_x == 'center':
            x -= text_width // 2
        if self.anchor_y == 'bottom':
            y -= text_height
        elif self.anchor_y == 'center':
            y -= text_height // 2
        fade = self.visibility
        draw.text((x, y), self.text, (255, 255, 255, int(255 * fade)))


badge = window.layer(
    Badge, '97%, 3%', 'right', 'top', None, None, None, None, 'recording'
)
...
badge.hide()
```

`window.layer` takes the class, then the fields every layer has - `position`,
`anchor_x`, `anchor_y`, `fadeout_from`, `fadeout_for`, `fadein_by`, `fadein_for` - and
then your subclass's own fields in declaration order. It returns a `LayerHandle`, which
is how you show, hide, update or delete it.

A subclass applies the inherited fields itself, which is what the body above is doing:

- `position` is a `Coords`, given as a CSS-inspired string such as `'97%, 3%'` or
  `'100px, 200px'`. Resolve it with `as_px` against `draw.image_size`.
- `anchor_x` and `anchor_y` say which corner of what you draw lands on that position,
  so offset by the size of what you are drawing.
- `visibility` is how visible the layer is at this moment, from 1.0 to 0.0 as it fades.
  Scale the alpha of the colors you draw with.

Its fields are values, not references. `LayerHandle` keeps them via
`dataclasses.asdict`, which copies, so a field holding a live object will not be the
object the renderer draws; and updating a layer rebuilds it from those fields, so state
`draw()` left on `self` does not survive an update. Keep such state outside the layer.

A layer belongs to the window unless you say otherwise, and `Badge` above is one: its
position and the primitives it draws with are both in window pixels, and
`draw.image_size` is the window's size. Pass `stream_id=` to attach a layer to one
source instead, and both become the coordinates of that source's video frame, with
`draw.image_size` the frame's size, so the same `draw()` serves either. A stream that
shows part of its frame gives its layers that part as their frame.

---

## Showing part of a source

`source_rect` is a stream option that shows part of the source's frame, `(x, y, width,
height)` in the frame's pixels; None shows all of it:

```python
window.options(0, source_rect=(800, 400, 640, 360))   # zoom into part of camera 0
...
window.options(0, source_rect=None)                   # the whole frame again
```

- The stream's pane fits the rectangle's aspect and its video shows the rectangle. Boxes,
  masks and everything else drawn for the frame stay in the frame's pixels and map
  through it, so they stay on what they mark, and what falls outside the pane is clipped
  at its edge rather than drawn over a neighbor.
- The stream's layers and title are placed on the part shown: `'0%, 0%'` is the pane's
  corner, and a `Layer` subclass of the stream has the rectangle's size as
  `draw.image_size`. A box's label goes inside the box where, above it, it would leave
  the part shown.
- The rectangle may reach outside the frame, and the pane is black there; that is logged
  once for each stream.
- Speedometers and window layers are placed against the window and are not clipped.
- It applies from the next frame the window draws, as every option does, so a paused
  source shows a new rectangle with its next frame.
- It is refused at the call by a renderer that cannot show part of a stream, for the
  window (stream -1), and when it is not four finite numbers with a width and height
  above 0. `'source_rect' in display.capabilities().features` asks first.

An extension's content on a stream's draw is clipped with the rest of it, an application
pipeline's items too: `draw.clip` is the stream's pane in target pixels (its grid cell
without a layout, the part shown when it shows part), or None on the window's own draw.
Content that belongs outside the pane goes on the window's own draw.

---

## Layout

Without a layout, a window arranges its streams in a grid of its own. A `display.Layout`
given when the window is created says where each stream goes instead, and keeps areas
of the window for content of the application's own:

```python
layout = display.Layout(
    size=(1920, 1080),                                    # the units the layout is written in
    panes={
        0: display.Pane((0, 0, 1280, 1080)),              # the main camera, letterboxed
        1: display.Pane((1280, 0, 640, 540), fit='fill'), # cropped to fill its pane
        2: (1280, 540, 640, 270),                         # a bare rectangle letterboxes
    },
    areas={'status': (1280, 810, 640, 270)},
)
window = app.create_window('wall', (1920, 1080), layout=layout)
```

- `size` is an authoring space: every frame the window's content area takes it whole, so
  a layout written for 1920x1080 holds at any window size. `scaling='fit'`, the default,
  scales both axes alike and centers the layout, leaving the margins empty;
  `scaling='stretch'` scales each axis to fill the window. Text sizes given as a
  percentage follow the pane or area they are in; sizes in pixels stay pixels.
- A `'letterbox'` pane fits the part of the frame shown inside itself and centers it. A
  `'fill'` pane crops that part about its center to its own shape: the crop is the
  stream's `source_rect`, so boxes stay on what they mark and are clipped at the pane, as
  in [Showing part of a source](#showing-part-of-a-source). A stream's own `source_rect`
  is what a pane fits or crops.
- What a stream draws stays in its pane, or its grid cell without a layout: a box's label
  by the pane's right edge moves left to end inside it, and anything still outside is
  clipped rather than drawn over a neighbour. Window layers, layers in an area and
  speedometers are not clipped.
- A stream without a pane is not drawn. Its frames still reach the window's extensions,
  so an extension can draw it itself with `ctx.video(id)`. Its speedometers belong to
  the window and still draw.
- Nothing draws in an area unless asked. A window layer placed in one with `area=` is
  laid out on it: its position, a percentage text size and an image's `scale` are of the
  area, and a `Layer` subclass has the area's size as `draw.image_size`.

  ```python
  window.text('2%, 50%', 'tracking 12 people', anchor_y='center', area='status')
  ```

- Panes and areas lie inside `size` and do not overlap; a layout that breaks either is
  refused when it is made. A renderer without `layout` in its capabilities refuses
  `layout=`.

`display.Layout.primary_secondary(streams, size)` is OpenGL's multi-resolution layout: the
first two streams share the left of the window as a grid, and the others a strip a
quarter of its width on the right. `inference.py --multi-res-layout` uses it on every
renderer that takes a layout; on Vulkan a click selects a primary stream and a click on a
secondary swaps the two, as on OpenGL ([Selecting a pane](#selecting-a-pane)).

### What is under a point

`window.locate((x, y))` says what lies under a point of the window, in the window's
pixels from its top-left, any title bar included:

```python
found = window.locate((x, y))
if found is None:
    ...                           # a margin, a gap between panes or a title bar
elif found.stream_id is not None:
    print(found.stream_id, found.xy, found.on_image)   # xy: the point in that frame's pixels
else:
    print(found.area, found.xy)                        # xy: the layout's units from its corner
```

It answers from the frame drawn last, through the same mapping that drew it, on the
calling thread and without waiting. On a pane `on_image` is False where the point lies on
the pane's letterbox bars or off the frame. Without a layout it answers too, a stream's
pane then being where its frame is drawn.

### Exchanging two streams' panes

`window.swap_panes(a, b)` exchanges the panes of two streams; where only one has a pane,
the other takes it. Both show in their new panes in the next frame the window draws, from
the frames they have. The panes themselves do not move or change size.

---

## Your own graphics pipeline

Register a class, and emit into it by name:

```python
display_vk.register_pipeline('my_bars', BarPipeline)
```

`register_pipeline` is process-wide, so register at import and every window built
afterwards can use the name. The factory is called with a `PipelineContext` the first
time something is emitted into that name in a given window, and the pipeline it returns
is reused for the life of that window. A name nothing emits into costs nothing.

### Names you own

Names beginning `ax_` belong to the renderer and are refused, both for pipeline names
and for resource keys. Any other name is yours and stays yours: nothing the renderer
gains in a later release can take a name you have chosen. Registering the same name
twice with the same factory is a no-op; with a different factory it raises.

### What the render pass gives you

Your pipeline has to be compatible with the renderer's render pass, which means:

- **One color attachment, and no depth or stencil attachment.** This renderer
  composites in 2D. A pipeline must not declare depth or stencil state, and occluding
  3D geometry is not possible here.
- One sample per pixel. A pipeline asking for multisampling will fail to create.
- One subpass, at index 0.
- The attachment is cleared at the start of the frame and stored at the end.

And three things follow from how a frame is recorded:

- The render pass your pipeline was created against holds for the life of the window.
  The extent does not: a target is recreated at a new size without rebuilding the
  pipelines drawn into it, so `PipelineContext.extent` is the size at the time the
  pipelines were first built. A pipeline that needs the target size takes it from its
  items.
- Viewport and scissor are dynamic state, set before every flush: the viewport to the
  whole target, and the scissor to the draw's `clip`, or to the whole target when it has
  none. You are free to narrow the scissor for your own clipping without restoring it,
  within `draw.clip` to stay clipped, and you cannot be clipped by a pipeline that did.
- Within a band, pipelines flush in first-use order and all your items arrive in one
  batch.

### Building the pipeline

`PipelineContext` carries `device`, `gpu`, `render_pass` and `extent`, along with
`imports_dmabuf`, `imports_iosurface`, `imports_d3d11` and `queue_family` for a pipeline
that brings memory of its own, `target_format`, the `VkFormat` its pipelines draw into,
and `blendable`, whether the device blends that format (where it does not, only
`blend='none'` builds). It builds pipelines for you:

```python
layout, pipeline = ctx.graphics_pipeline(
    vert=display_vk.Shader(VERT_SOURCE, 'vert'),   # or SpirV(code, entry), or bytes
    frag=display_vk.Shader(FRAG_SOURCE, 'frag'),
    descriptor_set_layout=None,      # one layout, or a list of them
    push_constant_size=0,
    push_constant_stages=vk.VK_SHADER_STAGE_VERTEX_BIT,
    topology=vk.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    vertex_bindings=(),
    vertex_attributes=(),
    blend='alpha',                   # 'alpha', 'premultiplied', 'additive' or 'none'
    blend_equation='add',            # 'add', 'max' or 'min'
    polygon_mode=None,
    line_width=1.0,
)
```

It returns `(pipeline_layout, pipeline)`. You own both and destroy them in your
`cleanup`.

`blend` sets the color blend factors: `'alpha'` for straight source-alpha color,
`'premultiplied'` for color that already carries its alpha, `'additive'` for content
that only brightens, and `'none'` to write the color as it is. `blend_equation` is the
color blend operation: `'add'`, `'max'`, which keeps the brighter of source and
destination, or `'min'`, the darker. Vulkan ignores the factors under max and min. In
every blending mode the alpha channel accumulates coverage with max.

`ctx.image_sampler_layout(n)` builds a descriptor set layout of `n` combined image
samplers at the fragment stage, for a pipeline that samples textures.

`polygon_mode` and `line_width` are the two rasterizer states that need a device feature
behind them: `VK_POLYGON_MODE_LINE` or `_POINT` needs `fillModeNonSolid`, and a width
other than 1.0 needs `wideLines`. Ask for the feature from an
[extension](#extensions-joining-every-frame), or the device will not have it enabled and
the pipeline is invalid use.

### Emitting

```python
draw.emit('my_bars', item, band=display.Band.OVERLAY)
```

`item` is opaque to the renderer. It is handed back, with every other item emitted for
that pipeline this frame, to your `flush`, which is the only thing that interprets it.
Its shape is whatever your pipeline and its shaders agree on: a list of vertices, a
tuple of push-constant values, a texture and a rectangle.

`emit`, `resources`, `device`, `gpu`, `to_ndc` and `window_to_ndc` are on the Vulkan
draw, not on the renderer-neutral `Draw`. Code that reaches them is Vulkan code by
definition, since it registered a pipeline and wrote GLSL.

### Coordinates

Emitted geometry is in normalized device coordinates: x and y each run from -1 to +1
across the render target, x left to right and y top to bottom. Two calls convert:

- `draw.to_ndc(p)` from a pixel in the video frame, the whole frame even where the pane
  shows part of it. This is the space the built-in primitives use, and
  `draw.image_size` is its extent.
- `draw.window_to_ndc(p)` from a window pixel, bypassing this draw's pane offset and
  scale, for content placed against the window rather than against a source's frame.
  `draw.canvas_size` is the pane this draw occupies, in window pixels.

A size converts as the difference between two points. The window's own draw has no
video behind it: its pixels are the window's content area, the window below any title bar
the renderer draws, so on a window without one the two agree.

### Inside flush

```python
def flush(self, cmd, items, resources, device, gpu):
    ...
```

`cmd` is the command buffer, inside an active render pass. `items` are the objects you
emitted, untouched and in emission order. `resources` is the
[store](#resources-that-outlive-a-frame) of the source they came from. `device` and
`gpu` are the same objects as `ctx.device` and `ctx.gpu`.

Bind your own pipeline. Do not begin or end a render pass, and do not submit.

### Push constants

Vulkan wants a pointer, so the bytes have to live somewhere that does not move.
`ctx.push_buffer(size)` gives you a `PushBuffer` for that: build one per pipeline at
construction and reuse it for every item, because packing into it does not allocate.

```python
self.pc = ctx.push_buffer(8 * 4)                       # once, in __init__
...
self.pc.pack('8f', x, y, w, h, r, g, b, a)             # or pack_into(fmt, offset, ...)
self.pc.push(cmd, self.layout, vk.VK_SHADER_STAGE_VERTEX_BIT)
```

---

## Resources that outlive a frame

A `ResourceStore` holds the GPU resources belonging to one source stream, or to the
window. Resources are created on first use and kept for the life of the window, so a
draw asks for what it needs every frame and gets the same object back:

```python
buffer = resources.get_or_create(
    'meter_vertices', lambda: display_vk.VertexBuffer(device, gpu, bytes_per_vertex=8)
)
```

Reach the store from `draw.resources` outside a pipeline, or from the `resources`
argument inside `flush`. Keys beginning `ax_` are refused, for the same reason pipeline
names are.

`VertexBuffer` is a persistently-mapped host-visible buffer for per-frame vertex data.
`append(data)` takes a list of floats, or float32 data behind the buffer protocol - a
numpy array of any shape, a `memoryview`, `bytes` - and copies it into the buffer in one
step. It returns `(first_vertex, vertex_count)` and advances a cursor that the renderer
resets once a frame, so successive appends accumulate this frame's geometry into one
buffer for one draw call. Each frame appends into a region of its own, one per frame in
flight, so a frame still being drawn keeps its vertices while the next is written;
`first_vertex` counts from the start of the whole buffer, so bind it at offset 0 and
draw from `first_vertex`, as above. It returns `(0, 0)` when the frame's region is full,
in which case draw nothing; it warns once, and takes `max_vertices`, what one frame can
append, at construction (8192 by default).

`StaticImageTextures` is an image uploaded once and sampled for as long as the store
keeps it: read from a file, or given as a uint8 array with
`StaticImageTextures.from_array(device, gpu, resources.strategy, set_layout, pixels)`,
`(height, width, 4)` RGBA or `(height, width)` of one channel, which a shader reads as
red. Bind its `descriptor_set` in `flush`. `mip_levels=` gives it that many mip levels,
built from the image when it is made and sampled trilinear, so an image drawn smaller
than it is, a glyph atlas at a small text size among them, stays smooth; the whole chain
of a `w` x `h` image is `max(w, h).bit_length()` levels, and a device that cannot hold
the count refuses it by name. Each level averages the 2x2 texels above it, so images
packed side by side, as glyphs are, need a gutter of `2 ** (mip_levels - 1)` texels to
stay apart at the smallest level.

To hold something else - a texture, a uniform buffer, a descriptor pool - subclass
`display_vk.GpuResource`. The renderer calls it in this order, and each call is the
point at which what it does is safe:

| Call | When | What belongs there |
|------|------|--------------------|
| `upload(slot)` | after the fence for `slot` is signaled | writing that slot's memory |
| `prepare(cmd)` | before the frame's render passes begin | layout transitions, copies, barriers |
| `reset_frame()` | once a frame, before anything flushes | per-frame cursors |
| `finish(cmd)` | after the frame's last render pass has ended | copies out of the target |
| `cleanup()` | once at teardown, after a device wait idle | destroying what it owns |

A store is hooked once a frame, however many of the frame's draws share it.

There are `display_vk.FRAMES_IN_FLIGHT` slots, so a resource written every frame needs
one copy of its memory per slot.

Create a resource where its first use needs it. `flush` runs inside the render pass,
after `prepare` has already run for the frame, so a resource created there is first
prepared on the next frame. A vertex buffer needs no `prepare` and can be created in
`flush`, as the hello-world does. A texture, whose upload and layout transition belong
in `prepare`, is created from `draw()` through `draw.resources`, or gates its first draw
until its `prepare` has run.

---

## Extensions: joining every frame

A drawable draws when you push it and a layer draws where you put it. A
`UserExtension` joins the window itself: it is called for each frame a source delivers
and for every frame the window draws, it can render passes of its own before the
window's draws and effects over its finished frame, and it is the only seam that can
change how the Vulkan device is created.

```python
class Wireframe(display_vk.UserExtension):
    requires = frozenset({'pipelines'})

    def vk_device_features(self, gpu):
        return display_vk.FeatureRequest(core={'fillModeNonSolid': True})

    def on_attach(self, caps):
        ...

    def on_frame(self, ctx):
        if ctx.source_id == -1:      # the window's own draw, which has no video
            return
        ctx.draw.emit('my_wires', geometry, band=display.Band.HUD)

    def on_detach(self):
        ...


with display.App(renderer='vulkan') as app:
    window = app.create_window('demo', (640, 360), extensions=[Wireframe()])
```

`extensions` is keyword-only, and a sequence passed in the `expose_surface` slot raises
`TypeError` rather than being quietly taken for a flag. An extension implements only the
hooks it needs.

`on_frame` is given a `display_vk.VKFrameContext`, which is a `display.FrameContext`:
`draw` (the Vulkan draw for this frame), `source_id` (the stream, or -1 for the window's
own draw), `frame_index`, the window's size and scale (see
[What an extension is told](#what-an-extension-is-told)), and `offscreen`, the window's
`OffscreenContext`.

### Passes before the frame

An extension can render an image of its own each frame, such as a coverage mask, and the
window's draws sample it in the same frame. `ctx.offscreen` makes offscreen targets,
resource stores and draws on the window's device, and `ctx.add_pass(target, draws)` on
the window's frame context renders them before the window's draws, in the same
submission:

```python
class Holes(display_vk.UserExtension):
    requires = frozenset({'passes', 'pipelines'})
    target = None

    def on_frame(self, ctx):
        if ctx.source_id != -1:          # passes join the window's own frame context
            return
        if self.target is None:
            self.target = ctx.offscreen.offscreen_target(w, h, format=vk.VK_FORMAT_R8_UNORM)
            self.store = ctx.offscreen.resource_store()
        mask = ctx.offscreen.new_draw(self.store, display_vk.VKCanvas.full((w, h)))
        mask.emit('my_mask', coverage, band=display.Band.HUD)
        index = ctx.add_pass(self.target, [mask])
        ctx.draw.emit('my_dim', self.target.sampler_descriptor(index),
                      band=display.Band.VIDEO + 10)
```

- `add_pass` returns the index of the target image the pass renders into, and the
  window's draws sample it through `target.sampler_descriptor(index)` with no wait. Each
  pass into a target renders into its next image, so a second pass into the same target
  in one frame returns the next index.
- Passes render in the order they are added, extension by extension, before the window's
  draws. A pipeline emitted into a target is built for that target's format on first
  use, so the same pipeline names draw into an R8 mask and into the window. A target's
  format is one the device both renders to and samples. The built-in pipelines blend, so
  they are refused on a format the device cannot blend, such as `VK_FORMAT_R32_UINT`; a
  pipeline of your own built with `blend='none'` draws there.
- Only the window's own frame context, `source_id` -1, takes a pass, and only while its
  `on_frame` runs. A source's `on_frame` runs only on the frames that source delivers,
  so passes are refused there, by name, as they are once a frame has been drawn.
- `ctx.offscreen` offers `offscreen_target`, `resize_target(width, height, target)`,
  `release_target`, `read_pixels(target, rect=None)`, `resource_store()` and
  `new_draw(store, canvas)`, which work as `VKContext`'s do, and a pass takes only the
  targets and draws made through it. None of the window's own calls are there: the
  window draws, submits and presents its frames itself. Use it from the render thread,
  where the hooks run; `read_pixels` may be called from any thread.
- A target keeps its size until `resize_target` changes it. Whatever the extension still
  holds when the window closes is released after its `on_detach`, and a read it still
  holds keeps the pixels of its frame.

### A source's frames

`ctx.video(source_id)` gives an extension the frames of any source the window shows, as
this frame draws them, and None before that source's first frame and while it is
closed. `emit_video` draws them onto any rect of any draw of the frame, from any part of
the source, through the renderer's own color conversion, so a thumbnail, a zoomed inset
or a picture-in-picture needs no shader for any pixel format:

```python
def on_frame(self, ctx):
    if ctx.source_id != -1:
        return
    if (video := ctx.video(1)) is not None:
        ctx.draw.emit_video(video, rect=(1500, 20, 400, 225), band=display.Band.HUD)
        ctx.draw.emit_video(video, rect=(1500, 260, 400, 225),        # zoomed: the
                            source_rect=(800, 400, 320, 180),         # source's pixels
                            band=display.Band.HUD)
```

- `rect` is in the pixels of the draw it is emitted on: the window's own draw is the
  window's content area. `source_rect` is in the source's pixels.
- The frame a source's first image arrives in already shows it.
- The `SourceVideo` returned has `format_name` and `size`, and nothing that fills or
  releases the source's frames. It belongs to the frame it was taken in: take it again
  each frame, since a later frame refuses it and a source can change format or size.

A pipeline of your own that wants the pixels as RGB, whatever the source's format, can
have the renderer convert them once, into a target of its own at the size it needs, as a
pass before the frame:

```python
view = ctx.offscreen.new_draw(self.store, display_vk.VKCanvas.full((480, 270)))
view.emit_video(video, rect=(0, 0, 480, 270))           # the whole source, scaled
index = ctx.add_pass(self.rgb, [view])                  # self.rgb: an R8G8B8A8 target
ctx.draw.emit('my_effect', self.rgb.sampler_descriptor(index), band=display.Band.HUD)
```

The cost of that pass is the bytes it writes. Measured on an Intel iGPU, a full-size view
of a source cost 0.27 ms at 1080p, 1.2 ms at 4K and 4.7 ms at 8K for each new frame of
each source, against 0.3 ms to draw the same frame straight onto a 1080p window; a
480x270 view costs a fraction of that. Convert at the size the effect samples at.

### Sampling the planes yourself

A pipeline can instead sample a source's planes directly, and convert them itself, at no
cost beyond its own draw. `ctx.draw.sample(video)` gives the `SampledTextures` to put in
the item and bind in `flush`, as for a ring of your own (see
[Driving the Vulkan Renderer](driving-the-vulkan-renderer.md)). In `flush` it also says
how to convert what the slot holds:

- `format_name`: the source's pixel format.
- `yuv_matrix`: for a YUV format, the conversion rows of the frame in the slot sampled,
  twelve floats as `display_vk.yuv_matrix_for` gives them: three rows of
  `(y, u, v, bias)`, with `rgb = dot(row.xyz, vec3(y, u, v)) + row.w` for each channel.
  None for the other formats.

The descriptor set binds the format's planes in order, each a combined image sampler at
the fragment stage, so a layout from `ctx.image_sampler_layout(n)` with the plane count
is compatible with it:

| Format | Bindings |
|--------|----------|
| `NV12` | 0: Y `R8`, full size; 1: UV `R8G8`, half width and height, rounded up |
| `NV16` | 0: Y `R8`; 1: UV `R8G8`, half width rounded up, full height |
| `P010` | 0: Y `R16`; 1: UV `R16G16`, half width and height; 10 bits in the high bits of 16 |
| `I420` | 0: Y `R8`; 1: U `R8`; 2: V `R8`, U and V half width and height, rounded up |
| `Y42B` | as `I420`, with U and V half width rounded up, full height |
| `Y444` | as `I420`, with U and V full size |
| `YUY2` | 0: `R8G8B8A8` of half width, each texel `(Y0, U, Y1, V)` of two pixels |
| `GRAY` | 0: `R8` |
| `RGBA`, `RGBX`, `BGRA`, `BGRX` | 0: `R8G8B8A8`, sampled as RGBA whatever the byte order |
| `RGB`, `BGR` | 0: `R8` three times the width: a pixel's bytes in the format's order |

A shader that handles one format is short; one that handles every format is the view
above, which the renderer converts for you.

### Areas and panes

The window's own frame context gives an extension the layout's places, in the image
space of `ctx.draw`, the window's content area:

```python
def on_frame(self, ctx):
    if ctx.source_id != -1:
        return
    x, y, w, h = ctx.area('status')                     # the layout's area this frame
    ctx.draw.rectangle((x, y), (x + w, y + h), fill=(20, 20, 20, 255))
    if (pane := ctx.pane(self.selected)) is not None:   # where stream `selected` is drawn
        px, py, pw, ph = pane
        ctx.draw.rectangle((px, py), (px + pw, py + ph), outline=(244, 190, 24, 255), width=4)
```

`ctx.area` refuses a name the layout lacks. `ctx.pane` is None for a stream without a
pane or with no frame drawn yet; without a layout it is where the stream's frame is
drawn. Both are taken on the window's frame context, `source_id` -1, and refused on a
source's.

### Effects over the window

An effect costs least where the pixels are drawn in the first place. From the cheapest:

- **Gray a stream.** `window.options(stream_id, grayscale=g)` grays a stream's video by
  `g`, from 0 for none to 1 for fully gray, as the OpenCV and OpenGL renderers do, and
  its results stay in color. `grayscale_area` grays only the `'left'`, `'right'`,
  `'top'` or `'bottom'` half of it, as on OpenGL, and is `'all'` by default. Both apply
  where the video is drawn and cost nothing of their own.
- **Draw a stream yourself.** `window.options(stream_id, show_video=False)` leaves the
  stream's video undrawn, and everything else on its draw drawn. An extension draws the
  video instead, on the stream's own draw, with a pipeline of its own, so a lookup table,
  a non-linear grade or a vignette costs the one draw the renderer would have made:

  ```python
  def on_frame(self, ctx):
      if ctx.source_id != 0 or ctx.draw.options.show_video:
          return
      ctx.draw.emit('my_grade', ctx.draw.sample(ctx.video(0)), band=display.Band.VIDEO)
  ```

  [Sampling the planes yourself](#sampling-the-planes-yourself) has what it binds.
- **Blend over the frame.** A pipeline built with `blend='alpha'`, emitted on the
  window's own draw at a band above the video, tints, darkens or fades what is under it,
  as the mask pass above does. It reads and writes each pixel it covers.
- **Sample the finished frame.** An effect that needs the frame's own pixels, such as a
  blur, a bloom, a distortion or a pixelation of the whole frame with its overlays,
  draws in `on_present`. It is the only one of the four that costs a pass over the
  whole window.

```python
class Fade(display_vk.UserExtension):
    requires = frozenset({'present_pass'})
    alpha = None

    def on_present(self, ctx):
        if self.alpha is not None:              # only on the frames it shows
            ctx.show_composite(alpha=self.alpha)
```

- `on_present` is called for every frame the window draws, after every `on_frame`, with
  a `display_vk.PresentContext`: `draw`, a draw over the whole window; `composite`, the
  window's finished frame; `frame_index`; and `offscreen`.
- `ctx.show_composite(rect=None, alpha=1.0, source_rect=None)` draws the finished frame
  onto a rect of the window, from a part of it, in the window's pixels, as the window's
  own draw has them: a fade, a zoom, or the frame shrunk inside a border of your own. A
  pipeline of your own samples it instead: `ctx.composite.descriptor_set` binds it to a
  pipeline built on `image_sampler_layout(1)`, and `ctx.composite.size` is the image's
  size in pixels. The context and its composite belong to the frame they are given for,
  and a later frame refuses them.
- On a frame where a present extension draws, the window renders its frame into the
  composite, then draws the present draws in extension order, then its title bar if it
  has one. A frame on which none draws is rendered as it would be without them.
- A window with a present extension keeps a composite at its own size, two images of
  it: 17 MB at 1080p, 66 MB at 4K and 265 MB at 8K.
- Every present extension samples the same finished frame, so one effect does not see
  another's.

Measured on an Intel iGPU, a frame of seven 1080p streams took this much GPU time:

| Window | Plain frame | With an effect | Added |
|--------|-------------|----------------|-------|
| 1080p | 0.62 ms | 1.05 ms | 0.43 ms |
| 1440p | 0.83 ms | 1.53 ms | 0.70 ms |
| 4K | 1.20 ms | 2.66 ms | 1.46 ms |
| 8K | 3.93 ms | 9.79 ms | 5.85 ms |

The added time is one read and one write of every pixel of the window. That is bound by
memory bandwidth, which an integrated GPU shares with the CPU, and GPU vendors'
optimization guides budget any full-screen pass the same way. Draw an effect only on the
frames where it shows, and take a cheaper route above where one can express it.

### Knowing a frame was submitted

`on_submit(ctx)` is called after each frame the window submits and presents, with a
`display_vk.SubmitContext`: `token`, the frame's submission token; `frame_index`; and
`complete`, which says without blocking whether the frame has finished, as the window last
found, so a frame that has finished reads complete from the window's next frame on, or once
the window has nothing more to draw. Keep the context to ask later:

```python
def on_submit(self, ctx):
    self.pending.append(ctx)
    while self.pending and self.pending[0].complete:
        finished = self.pending.popleft()
        ...
```

An application driving a `VKContext` itself has the same from `draw_frame`, which
returns the token, and `frame_complete(token)`.

### A source closing

`on_clear_state(source_id)` is called on the render thread when the application calls
`window.clear_state(source_id)`, and when the source closes, before the window draws
again. An extension that keeps anything for a source between frames, such as tracks or a
history of its frames, forgets it there. While a source is closed its pane is blank, its
frames are ignored and `ctx.video(source_id)` is None; options and layers sent for it
meanwhile hold when `window.open_source(source_id)` and its next frame bring it back.

### Declaring what the device must support

The renderer reads these while it builds the Vulkan instance and device, which happens
before any hook runs, so declare them as class attributes or set them before the window
is created:

| Attribute | What it declares |
|-----------|------------------|
| `requires` | capability names from `Capabilities.features` this extension needs |
| `vk_instance_extensions` | Vulkan instance extension strings your code needs |
| `vk_device_extensions` | Vulkan device extension strings your code needs |
| `vk_api_version` | the lowest Vulkan API version your code works against |
| `vk_device_features(gpu)` | returns a `FeatureRequest`, or None |

The renderer's own floor is Vulkan 1.1. A device below the version the window needs is
refused by name when the window is created, as is one without a graphics queue or a
hardware-native upload path.

`FeatureRequest.core` names fields of `VkPhysicalDeviceFeatures`, so
`{'fillModeNonSolid': True}` enables wireframe; a name that is not a field is refused
when the `FeatureRequest` is built. `FeatureRequest.pnext` holds feature structs as
pyvulkan objects, a `VkPhysicalDeviceVulkan12Features` and the like, each with its
`pNext` NULL and each struct type at most once; a `VkPhysicalDeviceFeatures2` is
refused, since core features go in `core`. The renderer chains copies of the structs, so
the same objects may be returned for every window.

The renderer enables the union of its own needs and every extension's: `core` fields are
OR-ed and `pnext` nodes are chained, so one extension's declarations cannot weaken
another's or the renderer's. A `VkPhysicalDeviceVulkan11Features`,
`VkPhysicalDeviceVulkan12Features` or `VkPhysicalDeviceVulkan13Features` has the
renderer's own flags OR-ed into its copy. `create_window(extensions=...)` refuses, at the
call, extensions whose device needs, the API version, device extensions and `core` and
`pnext` features, no Vulkan device here meets, naming the extension and the feature or
device extension it asked for.

An extension carries its own configuration. `Options` is the renderer's, checked against
its own annotations, and there is no way to add a field to it.

### Refusals

`create_window` refuses, naming what is missing, when the selected renderer does not
accept extensions at all or lacks a capability one of them lists in `requires`. That is
the answer an application gets on a non-Vulkan renderer, rather than content that
silently never appears.

---

## When a window draws

A window draws a frame when something it shows changes: a frame pushed to it, its
options or layers, a source closing or opening, a frame read, a window event such as the
window being uncovered, the splash while it shows, and a window layer while it fades or
when it appears or goes. Between those it draws nothing, and the display loop sleeps
until a message or the window system wakes it, so a window showing a still image costs
nothing. A source's layers are drawn with that source's frames.

A window draws at most once an interval. `app.run()`, and a window used without `run()`,
take the renderer's own, 1/60 s on Vulkan; `app.run(interval=...)` sets another, in
seconds. A frame read, `read_frame()` or `render()`, is drawn at once, and a surface draws
only for reads.

An extension whose drawing moves by itself, such as a pulse or a fade, asks for the next
frame in each frame it moves:

```python
class Pulse(display_vk.UserExtension):
    def on_frame(self, ctx):
        if ctx.source_id != -1:
            return
        w, h = ctx.draw.image_size
        alpha = int(127 + 127 * math.sin(time.monotonic() * 4))
        ctx.draw.rectangle((10, 10), (w - 10, h - 10), outline=(255, 0, 0, alpha), width=6)
        ctx.request_frame()  # draw again one interval from now
```

`PresentContext.request_frame()` does the same from `on_present`. An extension that draws
what a source's frames carry never needs it: each frame draws. The window calls `on_frame`
for its own draw, `on_present` and `on_submit` only for the frames it draws, so a context
kept past its frame refuses `request_frame`. An application that changes what an extension
draws from a thread of its own asks the window with `window.request_frame()`, from any
thread.

### Presentation

`window.options(-1, present_mode='mailbox')` chooses how the window presents its frames,
one of `display_vk.PRESENT_MODES`, and can change it while the window is open:

| Mode | A finished frame is shown | Tearing and latency |
|---|---|---|
| `fifo`, the default | at a refresh of the display, each frame in turn; a window drawing faster than the display waits for it | never tears |
| `mailbox` | at the next refresh, the newest replacing any not yet shown | never tears; the lowest latency |
| `immediate` | at once | may tear |

Every Vulkan driver offers `fifo`; the others depend on the driver and the window system.
A mode the display does not offer is logged with the modes it does, and the window keeps
the one it has. A name not in `PRESENT_MODES`, a stream id other than -1, and a present mode
on a surface are refused at the call.

---

## Resizing

A window takes its size from its window system. The user drags its edges, maximizes it or
makes it full screen, and the window draws its next frame at the new size, down to a
minimum of 160x90, or the size it was created at if that is smaller. Every stream is laid
out again for the new size in that frame, from the frame it has: a stream that sends no
more frames, such as a still image held open, keeps its place in the layout as the window
changes around it.

An application asks for a size or for full screen:

```python
window.resize(1280, 720)                  # logical pixels
window.options(-1, fullscreen=True)       # covers the screen the window is on
window.options(-1, fullscreen=False)      # back to the size and place it had
print(window.width, window.height)        # the size the window drew its last frame at
```

The window system has the last word on a window's size: a window keeps a size of its own
while it is maximized or full screen, and stays within its minimum and the screen. A
surface takes the size it is asked for. A window created at `display.FULL_SCREEN` starts
full screen, and leaving it gives it half the screen, centered. `resize` takes positive
ints, and `fullscreen` a bool for stream -1 of a window; anything else is refused at the
call, as both are on a renderer whose `capabilities().features` lacks `resize`.

A minimized window draws nothing until it is restored, and a frame read on it is refused at
once. On Windows and macOS a window goes on drawing while the user drags an edge or moves
it by its title bar, as on X11 and Wayland, so video keeps playing and each size is drawn
as it is reached. On Wayland the renderer draws the window's title bar: drag it to move the
window, double-click it to maximize or restore it, and press within 8 pixels of an edge to
resize it, the pointer showing that edge's cursor from the theme `XCURSOR_THEME` names, at
`XCURSOR_SIZE`.

Text sized as a share of the window changes size with it. While the size changes, such
text is drawn from the nearest glyph atlas the window has, scaled: at its size and place,
softer. A quarter of a second after the size last changed the window builds the exact
atlases, one a frame, and the text is crisp again.

### What an extension is told

Each frame context carries the window as that frame draws it:

| Field | What it holds |
|---|---|
| `window_size` | the window's size in logical pixels, any title bar the renderer draws included |
| `scale` | device pixels per logical pixel, see [The display's scale](#the-displays-scale) |
| `resized` | True on the first frame at this size and scale, the window's first frame included |
| `relayout` | on a source's context: True when the window draws the source's last frame again, laid out anew for a new size, scale or swap of panes; nothing in it is new |

`PresentContext` carries `window_size`, `scale` and `resized` too. An extension keeps what
it sizes to the window in step in one place:

```python
class Mask(display_vk.UserExtension):
    mask = None

    def on_frame(self, ctx):
        if ctx.source_id != -1 or not ctx.resized:
            return
        w, h = ctx.draw.image_size
        size = (round(w * ctx.scale), round(h * ctx.scale))   # the display's pixels
        if self.mask is None:
            self.mask = ctx.offscreen.offscreen_target(*size, format=vk.VK_FORMAT_R8_UNORM)
        else:
            ctx.offscreen.resize_target(*size, self.mask)
```

A source's `on_frame` with `relayout` True is a frame it drew before, placed somewhere
else: an extension that counts or tracks a source's frames skips it.

---

## The display's scale

Every size and coordinate the display API takes or gives is in logical pixels: points on
macOS and 96 DPI pixels on Windows, so a window asked for 1280x720 has the size on screen
of other applications' windows of that size. That covers `create_window` and
`create_surface`, `FULL_SCREEN` and `display.get_primary_screen_resolution()`, `width`
and `height`, `resize`, layouts, `locate`, positions and pixel text sizes, line widths,
`ctx.draw.image_size` and `ctx.window_size`.

A window renders at its display's scale, `window.scale` and `ctx.scale`: on a display at
200 percent, a 1280x720 window draws 2560x1440 pixels, and its text and lines are drawn at
the display's resolution. A window moved to a display of another scale follows it, as it
does a resize. On X11 and Wayland the scale is 1.

What is in the display's own pixels:

- the window's target, and `PipelineContext.extent`;
- an offscreen target an extension makes: size it with `ctx.scale`, as above;
- a draw's `clip`;
- frame reads: `read_frame()` and `render()` return the pixels drawn, so a 1280x720 window
  at a scale of 2 reads back 2560x1440. The rectangle a read takes stays in logical pixels,
  the window's pixels that `locate` takes. A title bar the renderer draws, as on Wayland,
  is not part of the frame, and a rectangle reaching into it is refused.

An application presenting through a `CAMetalLayer` of its own on macOS sets the layer's
scale with `display_vk_bindings.set_metal_layer_contents_scale(layer, scale)`, the layer as
an address and the scale its window's `backingScaleFactor`.

---

## Input

A Vulkan window reports what the user does to it, on X11, Wayland, Windows and macOS.
`window.events()` returns the events since it was last called and removes them, from any
thread:

```python
for ev in window.events():
    if ev.kind == 'pointer_down' and ev.button == 'left':
        print('pressed at', ev.x, ev.y, 'on', window.locate((ev.x, ev.y)))
    elif ev.kind == 'key_down':
        print(ev.key, repr(ev.text), sorted(ev.modifiers), 'repeat' if ev.repeat else '')
```

| Kind | Fields |
|---|---|
| `pointer_move`, `pointer_enter` | `x`, `y` |
| `pointer_leave` | |
| `pointer_down`, `pointer_up` | `x`, `y`, `button`: `left`, `middle`, `right`, `back` or `forward` |
| `scroll` | `x`, `y`, `dx` and `dy` in wheel notches, `dy` above 0 scrolling up, `dx` scrolling right, as the system's scroll setting turns the gesture |
| `key_down` | `key`, `text`, `repeat` |
| `key_up` | `key` |
| `resize` | `size`, once the window draws its first frame at it |
| `close` | the window's last event, whatever closed it |

Every event has `time`, on the `time.monotonic()` clock, and `modifiers`, those held of
`shift`, `ctrl`, `alt` and `super` (Command on macOS). `ev.kind` is a `display.InputKind`,
and a `str`, so it compares with the names above.

- **Positions** are in the window's logical pixels from its top-left, any title bar the
  renderer draws included: the pixels `locate` takes, so `window.locate((ev.x, ev.y))`
  names what the pointer is over. On Wayland the renderer's title bar is outside the
  window for the application: the pointer leaves as it moves onto it, and presses there
  move, maximize or close the window as before. A drag that leaves the window reports
  positions outside it until its `pointer_up`.
- **Keys** are named by the character they type without shift on the keyboard's layout,
  lowercase: `'q'` is the key marked Q whatever the layout, and an accented letter on a
  French layout is that letter. Keys that type no character have a name in
  `display.KEY_NAMES`, such as `enter`, `escape`, `f5`, `left`, `kp_1` and `shift`; a key
  with neither has `key` None. `text` is what a press types, with shift, caps lock and the
  layout applied, or None, as with Ctrl held or a dead key. A held key repeats as
  `key_down` events with `repeat` True, at the rate the system sets.
- **Waiting.** `window.events(timeout=0.5)` waits that long for an event, and
  `events(timeout=None)` until one comes. Once the window has closed and its events are
  taken it returns `[]` at once, so this loop ends with the window:

  ```python
  while (events := window.events(timeout=None)):
      for ev in events:
          ...
  ```

- **Events are kept once read**: a window keeps its events from the first `events()` call
  on, and before it only its `close`, so an application that never reads them holds none.
  Unread events are not kept for ever: the window holds the newest 1024, a move directly
  after another replacing it, and says once in the log when it drops one.
- **A window losing the keyboard** releases the keys held, each with its `key_up`, so a
  key is never left down.

`window.input_state` is a snapshot of the window's input, read from any thread without
waiting: `pointer`, None while it is outside the window, and the `buttons`, `modifiers`
and `keys` held. A renderer without `input` in its capabilities, or a window with no
display, reports no events but its `close`, and `input_state` is None.

### Keys and what they do

A window's keys are a table given when the window is made. The framework reads them and
calls the action; the application declares what each key does:

```python
import cv2


def save(ev):
    frame = window.read_frame(color_format='BGR').result(timeout=1)
    cv2.imwrite('frame.png', frame.to_numpy())

window = app.create_window(
    'Demo', (1280, 720), keys={'p': toggle_pause, 'ctrl+s': save, 'space': None}
)
```

- A key is a name from `display.KEY_NAMES` or the character it types without shift,
  lowercase, after any of the prefixes `shift+`, `ctrl+`, `alt+` and `super+`. It fires
  when pressed with exactly those modifiers held, and not as it repeats: `ctrl+s` does not
  fire for Ctrl+Shift+S. A key that names no key, such as `'Q'` or `'cmd+q'`, is refused
  when the window is made, naming `KEY_NAMES`.
- An action is a callable, `display.CLOSE`, or None. A callable is called with the
  `InputEvent` on a thread of the App's, one action at a time in the order the keys were
  pressed, so it may block or call anything on the window, `read_frame` included, without
  stalling the display. An action that raises is logged with its traceback, and the next
  one runs. `display.CLOSE` closes the window at once.
- `display.CLOSE_KEYS`, q, Escape and Space, close the window unless the table gives them
  another action; None takes one away. Ctrl+Q does not close it.
- Every key is still in `window.events()`, bound or not.

The OpenCV, console and OpenGL renderers keep close keys of their own and refuse `keys=`;
the null renderer takes a table and fires nothing, so an application that binds keys runs
with `--display none`.

### An extension that follows the pointer

`UserExtension.on_input(ctx)` is called on the render thread for each event the window
takes, before its next frame: `ctx.event` is the event, `ctx.state` the window's input
once the events taken with it have happened, and `ctx.locate((x, y))` the window's
`locate`. Input draws no frame by itself; an extension whose drawing follows it asks for
one with `ctx.request_frame()`. Every frame context carries the window's input as the
frame began, `ctx.input`, as does `PresentContext.input`.

```python
class Spotlight(display_vk.UserExtension):
    """Lights a square around the pointer."""

    def __init__(self):
        self.at = None

    def on_input(self, ctx):
        if ctx.event.kind in ('pointer_move', 'pointer_enter', 'pointer_leave'):
            self.at = ctx.state.pointer
            ctx.request_frame()

    def on_frame(self, ctx):
        if ctx.source_id != -1 or self.at is None:
            return
        x, y = self.at
        y -= ctx.window_size[1] - ctx.draw.image_size[1]    # the window draw is below any title bar
        ctx.draw.rectangle((x - 60, y - 60), (x + 60, y + 60), fill=(255, 255, 255, 60))
```

An exception in `on_input` surfaces as one in `on_frame` does. Without the hook, an
application reads `window.events()` on a thread of its own, sets its extension's state
and calls `window.request_frame()`.

### Selecting a pane

A press resolves to a stream through `locate`, and the stream's own layers follow it
through a swap or a resize. This is how `inference.py --multi-res-layout` exchanges a
primary and a secondary stream:

```python
selected = None
for ev in window.events():
    if ev.kind != 'pointer_down' or ev.button != 'left':
        continue
    at = window.locate((ev.x, ev.y))
    stream = None if at is None else at.stream_id
    if stream in primaries:
        selected = None if stream == selected else stream      # outline it, or not
    elif stream is not None and selected is not None:
        window.swap_panes(stream, selected)
        primaries[primaries.index(selected)] = stream
        selected = None
    else:
        selected = None
```

A press on a pane's letterbox bars is on that stream's pane, with `on_image` False.

---

## Hit-testing

`locate` says which stream is under a point; `hit_test` says which object. A custom
pipeline cannot be looked into, so what can be hit is registered as it is drawn: a draw
*claims* a shape for an object, and the window answers a point from the claims of the
frame it drew last, so a click resolves against what the user saw.

```python
hit = window.hit_test((x, y))
if hit is not None:
    print(hit.obj, 'at', hit.xy, 'of stream', hit.stream_id)
```

### What claims

- **The built-in boxes claim for the drawable being drawn.** Each drawable's `draw()` runs
  inside `draw.claiming(drawable)`, and inside it `labelled_box` and `labelled_polygon`
  claim what they draw, the box or polygon and its label, for that object. So a
  pipeline's detections, oriented boxes, poses, tracks and classifications are hit one by
  one with no code of the application's, as are an `axelera.app` meta's: each box names
  its `MetaObject`, or the meta itself where its type has no `Object` (instance
  segmentation). A click on a label names the object the label belongs to.
- **Anything else claims explicitly**, in the draw's image pixels, as the drawing methods
  take them:

  ```python
  draw.claim(obj, (x0, y0), (x1, y1))                  # a rectangle, inclusive
  draw.claim_polygon(obj, [(x, y), ...])                # 3 points or more, even-odd
  ```

  A claim takes a `band`, which ranks it as drawing in that band would. An object of
  None, a point that is not two numbers, a polygon of fewer than 3 points and a band that
  is not an int are refused at the call.
- **`draw.claiming(obj)`** names the object the built-in boxes claim for inside it, and
  `draw.claiming(None)` has them claim nothing. It nests.
- Outside any drawable the built-ins claim nothing: an extension drawing boxes in
  `on_frame`, and the built-in text, rectangle and image layers. A `Layer` subclass that
  draws itself is a drawable, so its boxes claim for it.
- Lines, keypoints, masks and trajectories claim nothing. A claim on an extension's
  offscreen pass is never hit; one on `on_present`'s draw is.

### Which claim wins

Of the claims under the point, whose clip also holds it:

1. a claim over the finished frame (`on_present`) wins over the frame's;
2. then the one in the higher band;
3. then the smaller, by its area on the window: a click inside a box nested in a bigger
   one names the smaller, a label over a box names the label's object, and a
   frame-sized classification never hides the detections inside it;
4. then the later stream's, then the later claim.

`hit_test` returns a `display.Hit`, or None over nothing claimed, on a title bar and
before the first frame:

| Field | What it holds |
|---|---|
| `obj` | the object the claim names |
| `xy` | the point in the pixels the claim was made in: the stream's frame for a stream's draw |
| `stream_id` | the stream whose draw claimed it; None for the window's own draw and for an effect |

### Clicks

A press carries what it hit: `ev.hit` on `pointer_down` and `pointer_up` is what
`hit_test` answered for the press's position against the frame on screen when the press
was made, however late the event is read. Other kinds carry None. For hover, call
`window.hit_test(window.input_state.pointer)`, or `ctx.hit_test(ctx.state.pointer)` in
an extension's `on_input`.

This follows the track the user clicks, and outlines it in the frames after:

```python
selected = None          # the clicked track's id

class Selected:
    """Outlines the selected track; pushed with each frame's results."""

    def __init__(self, tracks):
        self.tracks = tracks

    def draw(self, draw):
        for track in self.tracks:
            if track.track_id == selected:
                w, h = draw.image_size
                x0, y0, x1, y1 = track.bbox.to_pixels(w, h)
                draw.rectangle((x0, y0), (x1, y1), outline=(255, 255, 0, 255), width=4,
                               band=display.Band.OVERLAY + 10)

for ev in window.events():
    if ev.kind == 'pointer_down' and ev.button == 'left':
        selected = getattr(ev.hit and ev.hit.obj, 'track_id', None)
```

Keep what you need from a hit, the track id here, rather than the object: a frame's
object can hold that frame's buffers.

### A button

An extension draws in a reserved area of the window's layout and claims it, so a press
there names the button:

```python
class Pause(display_vk.UserExtension):
    def on_frame(self, ctx):
        if ctx.source_id != -1:
            return
        x, y, w, h = ctx.area('controls')
        ctx.draw.rectangle((x, y), (x + w, y + h), fill=(40, 40, 40, 255))
        ctx.draw.text((x + 8, y + 8), 'Pause', (255, 255, 255, 255))
        ctx.draw.claim(self, (x, y), (x + w, y + h), band=display.Band.LAYER)

pause = Pause()
window = app.create_window('Demo', (1280, 720), extensions=[pause], layout=layout)
...
for ev in window.events():
    if ev.kind == 'pointer_down' and ev.hit is not None and ev.hit.obj is pause:
        toggle_pause()
```

| Name | What it is |
|---|---|
| `Draw.claim(obj, p1, p2, *, band)` | claim the rectangle from `p1` to `p2` for `obj` |
| `Draw.claim_polygon(obj, points, *, band)` | claim a closed polygon for `obj` |
| `Draw.claiming(obj)` | the object the built-in boxes claim for inside it; None for nothing |
| `Surface.hit_test(xy)` | the `Hit` under a point of the frame drawn last, or None; on a window too |
| `display.Hit` | `obj`, `xy` and `stream_id` |
| `InputEvent.hit` | what a press hit on the frame on screen when it was made |
| `InputContext.hit_test(xy)` | the window's `hit_test`, in an extension's `on_input` |

The OpenCV, console and OpenGL renderers ignore claims and refuse `hit_test`; the null
renderer answers None. An application driving a `VKContext` itself publishes no frames,
so nothing resolves its claims.

---

## Performance

- **Emit, do not draw.** Every item for a pipeline arrives in one `flush` and should
  become one draw call, as the hello-world does. A `vkCmdDraw` per item throws away the
  batching the renderer does for you.
- **Pack geometry as float32 and append it whole.** A numpy array goes into a
  `VertexBuffer` in one copy; a list of Python floats has to be packed first. Build a
  frame's geometry as arrays on the thread that has the results, and emit each one as a
  single item.
- **Ship SPIR-V, not GLSL.** `Shader` source is compiled by a `glslang` subprocess the
  first time something is emitted into the pipeline, inside the frame's render pass.
  That is fine while you are developing and worth avoiding in anything you ship: pass
  `SpirV(code, entry)` to `graphics_pipeline` instead. The module is checked against
  `PipelineContext.spirv_version` before it reaches the driver; "Shaders as SPIR-V" in
  the driving guide has the compile lines and the layout the module must match.
- **Build once, in `__init__`.** Pipelines, layouts, push buffers and descriptor set
  layouts are per-window, not per-frame.
- **Size vertex buffers for the worst frame.** A full buffer drops geometry and warns
  once; it does not grow.
- `draw()` and `on_frame()` run on the render thread. Work that is not drawing belongs
  somewhere else.

---

## Errors and lifetime

An exception raised in `draw()`, in `on_frame()` or in a pipeline's `flush` is not
swallowed. It stops the render thread, is logged, marks the window closed, and is
re-raised from `App.__exit__` rather than from the `push` that supplied the object.

At teardown the renderer waits for the device to go idle, then calls `on_detach()` on
every extension and `cleanup()` on every pipeline and resource, so there is nothing in
flight to outlive what you destroy. An `on_detach()` that raises does not stop the rest:
every other extension is detached and the window released, then the error is raised.

The hello-world drives the display from a background thread, which is what happens when
you push frames without calling `run()`. An application that must own the main thread's
event loop uses `app.start_thread(worker)` and then `app.run()` instead; the seams on
this page work the same either way.

---

## Limits

Worth knowing before you design around them:

- **No depth or stencil attachment**, so no depth testing and no occluding 3D geometry.
- **Extensions and pipelines are Vulkan-only.** Drawables and custom layers work
  everywhere; anything reaching `emit` does not.
- **Adding a whole renderer is not a published seam.** The four above extend the
  renderers that exist.

---

## Where to look next

The docstrings in `axelera.runtime.display` and `axelera.runtime.display_vk` are the
reference for everything named here, including the parameters this page does not
enumerate. `display_vk.Pipeline`, `UserExtension`, `GpuResource` and `Draw` each state
the contract their subclasses have to keep.
