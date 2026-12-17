---
title: "axelera.runtime.display"
---
# `axelera.runtime.display`


Show pipeline results in a window, or render them offscreen.

An `App` picks the renderer and owns the windows. Most window systems need their
windows made on the main thread, so the App runs the display loop there and your
pipeline runs on a thread the App starts:

    from axelera.runtime import display

    def main(app):
        window = app.create_window('Detections', (1280, 720))
        for image in source:
            window(image, pipeline(image))

    with display.App(renderer='auto') as app:
        app.start_thread(main, (app,), name='InferenceThread')
        app.run()

`capabilities()` reports what a renderer can do before any window exists.

## Summary

| Name | Description |
|------|-------------|
| [App](#app) | The App instance manages the windows and event queues. |
| [Surface](#surface) | Created by `App.create_surface` to display inference results. |
| [Window](#window) | Created by `App.create_window` to display inference results. |
| [capabilities](#capabilities) | Report what `renderer` can do, without creating a window. |
| [Capabilities](#capabilities) | What a renderer can do, answerable before a window exists. |

---

### App

The App instance manages the windows and event queues.

Because most UI frameworks require that windows be created in the main
thread, any workload must be created in a sub thread using `start_thread`
and then the event handling must be processed using `run`.

**Args:**

- **renderer**: `'auto'` (or True) picks Vulkan where the host can use it, else OpenCV where there is a display, else the console. `'vulkan'`, `'opencv'`, `'console'` and `'iterm2'` name one, and raise if it cannot run here. `'none'` (or False, the default) shows nothing.
- **buffering**: Accepted for compatibility; no renderer reads it.

**Examples:**

```python
with display.App(renderer=args.renderer) as app:
    app.start_thread(main, (args, stream, app), name='InferenceThread')
    app.run()
```

**Constructor:**

```python
__init__(renderer: str | bool = False, buffering=True)
```

**Properties:**

- **`is_closed`** (`bool`): True if the window has been closed.
- **`has_thread_completed`** (`bool`): True once the worker thread started by `start_thread` has finished.

**Methods:**

#### classmethod capabilities

```python
capabilities() -> Capabilities
```

Report what this renderer can do. See `capabilities`.

#### create_surface

```python
create_surface(size, *, layout: Layout | None = None) -> Surface
```

Create a new Surface, with given size.

A surface is used for rendering frames without a window. Frames can be
retrieved from the surface instead of being displayed in a window.

See display.Surface for documentation on rendering to the surface and
accessing the rendered frame.

This method can be called from any thread.

**Args:**

- **size**: The size of the surface, as a tuple of (width, height) in logical pixels. Use FULL_SCREEN for full screen.
- **layout**: Where the surface shows each stream, a `Layout`, passed by keyword; None for the renderer's own grid. Refused on a renderer that does not list `layout` in its capabilities.

**Returns:** `Surface`: The created surface.

#### create_window

```python
create_window(title: str, size: tuple[int, int], expose_surface=False, *, extensions: Sequence[object] = (), layout: Layout | None = None, keys: Mapping[str, object] | None = None) -> Window
```

Create a new Window, with given title and size.

This method can be called from any thread.  The returned window may not
be visible immediately.

**Args:**

- **title**: The title of the window. (Not the title of the stream(s))
- **size**: The size of the window, as a tuple of (width, height) in logical pixels: points on macOS and 96 DPI pixels on Windows, so a window has the size on screen of other applications' windows of that size. Use FULL_SCREEN for full screen. The window system may resize it later; `Surface.width` and `Surface.height` give the size drawn last.
- **expose_surface**: If True, the rendered frames will be retrievable in the same way as using `create_surface`, in addition to being displayed in the window.
- **extensions**: `display_vk.UserExtension` instances that take part in this window's frames, passed by keyword. Refused, naming what is missing, if the selected renderer does not accept extensions or lacks a capability one of them requires.
- **layout**: Where the window shows each stream and the areas it keeps for its own content, a `Layout`, passed by keyword; None for the renderer's own grid. Refused on a renderer that does not list `layout` in its capabilities. `Surface.locate` maps a point of the window back to what is drawn there.
- **keys**: What the window's keys do, passed by keyword: `{'p': pause, 'ctrl+s': save, 'space': None}`. A key is the character it types without shift, lowercase, or a name in `KEY_NAMES`, after any of the prefixes `shift+`, `ctrl+`, `alt+` and `super+`; it fires when pressed with exactly those modifiers held, and not as it repeats. Its action is a callable, called with the `InputEvent` on a thread of the App's, one action at a time in order, so it may block or call anything on the window; `CLOSE`, which closes the window at once; or None, which takes a default away. `CLOSE_KEYS` close the window unless given another action. Every key is still in `Window.events`. Refused, as is a key that names no key, on a renderer that keeps close keys of its own: OpenCV, the console and OpenGL. An action that raises is logged, and the next runs.

**Returns:** `Window`: The created window.

#### wait_for_close

```python
wait_for_close() -> None
```

Block until all windows have been closed.

On console or null app this will return immediately.

#### start_thread

```python
start_thread(target, args=(), kwargs=None, name=None)
```

Start a worker thread, whose windows `run` then drives on the calling thread.

The thread starts immediately and is joined at the end of the `with`
block.  Arguments are similar to the standard `threading.Thread`
constructor. While the App has a window, a frame the worker pushes before
`run` has begun waits in its queue for it. An App with only surfaces
renders them on a display thread from the worker's first frame, whether or
not `run` is called.

#### run

```python
run(interval: float | None = None)
```

Start handling UI events on the calling thread.

This function blocks until the inference thread started by
`start_thread` has completed or until the window is closed by the
user.  The render loop exits when the window is closed, which sets
`is_closed` so that the inference thread can detect it and stop.
When frames pushed before this call already started a display thread,
that thread goes on handling the events and this function waits for it.

`interval` is the shortest time in seconds between two frames a window draws,
from 0; None, the default, takes the renderer's own, 1/60 s on Vulkan, 1/30 s on
OpenCV and 1/10 s on the console. A renderer that draws on a timer of its own,
OpenGL, keeps to it. Raises TypeError or ValueError for any other interval.

---

### Surface

Created by `App.create_surface` to display inference results.

Call the surface, `surface(image, objects, stream_id)`, to draw a frame: the same
as `push`. `objects` are the typed results of the frame, such as the
`DetectedObject` list `op.ax_detection` returns, and `stream_id` picks the
pane of a window that shows several streams.

**Properties:**

- **`width`** (`int`): The surface's width in logical pixels, as its last frame was drawn.
- **`height`** (`int`): The surface's height in logical pixels, as `width` gives its width.
- **`latest`** (`img.Image`): View the latest rendered frame, even if already popped.

**Methods:**

#### options

```python
options(stream_id: int, **options: dict[str, Any]) -> None
```

Set options for the given stream.

Valid options depends on the renderer being used. All renderers support title:str.
`source_rect` is refused here on a renderer that cannot show part of a stream,
for the window (stream -1), and when it is not a rectangle. `fullscreen` is
refused on a surface without a window, for any stream but -1, and when it is not
a bool.

#### delete

```python
delete(layer: LayerHandle, from_: float | None = None, fadeout: float | None = None) -> None
```

Delete the given layer from the stream.

#### layer

```python
layer(Layer: type[Layer], position: str | tuple[str, str] | Coords, anchor_x: str, anchor_y: str, fadeout_from: float | None, fadeout_for: float | None, fadein_by: float | None, fadein_for: float | None, *args, existing: LayerHandle | None = None, stream_id: int = -1, area: str | None = None) -> LayerHandle
```

Add a layer to the surface.

A Layer is a visual element in the surface, created and controlled in the application
code instead of within the inference stream.

It is not recommended to use this method directly, instead use the specific methods
for each supported layer, such as `text` or `image`. This method lists each argument
which is common to all layers (except for `Layer`), which are described below.

By default, upon creating a layer, it will be visible from the next frame rendered,
this can be avoided using the `fadeout_from` or `fadein_by` arguments. See below.

**Args:**

- **Layer**: The type of layer to create. This must be supported by the renderer being used by the surface. All builtin layers are supported by the CV and GL renderers.
- **position**: The position of the layer in the surface. This can either be a `Coords` object, or a string/tuple in a format parseable by the `Coords` constructor. See `Coords` for more details. If the layer belongs to a stream, the position is relative to the stream image size. If the layer belongs to the surface, the position is relative to the surface size.
- **anchor_x**: The anchor point of the layer in the x direction. This can be one of 'left', 'center', 'right'. The the x coordinate of the position will be located at this anchor.
- **anchor_y**: The anchor point of the layer in the y direction. This can be one of 'top', 'center', 'bottom'. The the y coordinate of the position will be located at this anchor.
- **fadeout_from**: The UNIX timestamp at which the layer should start fading out (i.e., be deleted). There are different behaviors which can occur based on this value. Firstly, if this is `None`, the layer will be visible indefinitely. If this is set to a timestamp in the future, the layer will be visible until that timestamp, after which it will start fading out (based on the value of fadeout_for). Finally, if this is set to a timestamp in the past, the layer will not be visible, or will be immediately fading out (depending on the value of fadeout_for). However, a `LayerHandle` will still be created, so the layer can be shown again later.
- **fadeout_for**: How long in seconds the layer will fade out for, after the `fadeout_from` timestamp is reached. This value is only used if `fadeout_from` is not `None`. If this is `None`, there will be no fadeout, and the layer will be hidden as soon as the `fadeout_from` timestamp is reached.
- **fadein_by**: The UNIX timestamp at which the layer should be fully visible. There are different behaviors which can occur based on this value. Firstly, if this is `None` or a timestamp in the past, the layer will be fully visible. If this is set to a timestamp in the future, the layer will be fully invisible until `fadein_for` seconds before that timestamp, becoming fully visible at the given timestamp. A LayerHandle will still be created even if the layer is not visible yet.
- **fadein_for**: How long in seconds the layer will fade in for, before the `fadein_by` timestamp is reached. This value is only used if `fadein_by` is in the future. For example, if fadein_by is 10 seconds in the future and fadein_for is 5 seconds, the layer will be fully invisible until 5 seconds before the `fadein_by` timestamp, at which point it will start fading in. The layer will be fully visible at the `fadein_by` timestamp. If this is `None`, the layer will immediately become fully visible at the `fadein_by` timestamp.

**Optional-args:**

existing:     If this is not `None`, the layer will be updated instead of created. This
              can be used to update the fields of an existing layer. The layer must be
              of the same type as the one being created. The layer will be updated in
              place, and a new LayerHandle will not be created. Default is `None`.

stream_id:    The id of the stream the layer belongs to. This is used to determine if
              the layer belongs to given stream, or to the surface.
              If this is -1, the layer belongs to the surface. Default is -1.

area:         The name of a reserved area of the surface's `Layout` to place a
              surface layer (stream_id -1) in, or None. The position, a percentage
              font size and an image's scale are then of the area. Refused for a
              stream's layer, and for a name the surface's layout lacks.

**Returns:** `LayerHandle`: A handle to the layer. This can be used to update the layer later.

#### text

```python
text(position: str | tuple[str, str] | Coords, text: str, anchor_x: float = default_anchor_x, anchor_y: float = default_anchor_y, fadeout_from: float | None = default_fadeout_from, fadeout_for: float | None = default_fadeout_for, fadein_by: float | None = default_fadein_by, fadein_for: float | None = default_fadein_for, color: Color = (244, 190, 24, 255), bgcolor: Color | None = (0, 0, 0, 192), font_size: int = _WINDOW_TEXT_SIZE, existing: LayerHandle | None = None, stream_id: int = -1, area: str | None = None) -> LayerHandle
```

Add the given text as a layer on the Surface.

The font, text color and background color of the text may be configured.

The following args are in addition to the common args described in `layer`.

**Args:**

- **text**: The text to display. This must be a string.

**Optional-args:**

color:       The color of the text. This is a tuple of 4 integers between 0 and 255,
             representing the red, green, blue and alpha channels respectively. Defaults
             to an orange color (244, 190, 24, 255).

bgcolor:     The background color of the text. This is a tuple of 4 integers between 0
             and 255, representing the red, green, blue and alpha channels respectively.
             Defaults to a smoked glass color (0, 0, 0, 192). None for no
             background.

font_size:   The size of the text: pixels, such as 24 or '24px', or a percentage of
             the height of the stream the layer belongs to, such as '5%', of the
             window's for a window layer, or of the area's for one placed in an
             area. Defaults to 32 pixels.

**Returns:** `LayerHandle`: A handle to the layer. This can be used to update the layer later.

#### image

```python
image(position: str | tuple[str, str] | Coords, path: str, anchor_x: float = default_anchor_x, anchor_y: float = default_anchor_y, fadeout_from: float | None = default_fadeout_from, fadeout_for: float | None = default_fadeout_for, fadein_by: float | None = default_fadein_by, fadein_for: float | None = default_fadein_for, scale: float | None = None, existing: LayerHandle | None = None, stream_id: int = -1, area: str | None = None) -> LayerHandle
```

Add the given image as a layer on the Surface.

The image is loaded from the given path. Currently, only images loaded from paths are
supported.

The following args are in addition to the common args described in `layer`.

**Args:**

- **path**: The path to the image to display. This must be a string.

**Optional-args:**

scale:      The size of the image as a fraction of the stream the layer belongs to,
            of the window for a window layer, or of the area for one placed in an
            area: the image's longer side takes this fraction of the same side,
            keeping its aspect ratio. Defaults to None, which draws the image at its
            own size in pixels.

**Returns:** `LayerHandle`: A handle to the layer. This can be used to update the layer later.

#### rectangle

```python
rectangle(position: str | tuple[str, str] | Coords, bottom_right: str | tuple[str, str] | Coords, fadeout_from: float | None = default_fadeout_from, fadeout_for: float | None = default_fadeout_for, fadein_by: float | None = default_fadein_by, fadein_for: float | None = default_fadein_for, color: Color | None = (255, 0, 0, 255), existing: LayerHandle | None = None, stream_id: int = -1, area: str | None = None) -> LayerHandle
```

Add a rectangle layer to the Surface.

The rectangle is defined by the top-left position and bottom-right position.

The following args are in addition to the common args described in `layer`.

**Args:**

- **position**: The top-left position of the rectangle. This can either be a `Coords` object, or a string/tuple in a format parseable by the `Coords` constructor. See `Coords` for more details.
- **bottom_right**: The bottom-right position of the rectangle. This can either be a `Coords` object, or a string/tuple in a format parseable by the `Coords` constructor. See `Coords` for more details.
- **fadeout_from**: Time in seconds after which the layer starts to fade out. Defaults to `default_fadeout_from`.
- **fadeout_for**: Duration in seconds for the fade-out effect. Defaults to `default_fadeout_for`.
- **fadein_by**: Time in seconds by which the fade-in completes. Defaults to `default_fadein_by`.
- **fadein_for**: Duration in seconds for the fade-in effect. Defaults to `default_fadein_for`.
- **color**: The color of the rectangle. This is a tuple representing an RGBA color, or None to draw nothing. Defaults to red.
- **existing**: An existing LayerHandle to update, or None to create a new layer. Defaults to None.
- **stream_id**: The stream identifier. Defaults to -1.
- **area**: A reserved area of the surface's layout to place it in, as in `layer`. Defaults to None.

**Returns:** `LayerHandle`: A handle to the layer. This can be used to update the layer later.

#### locate

```python
locate(xy: tuple[float, float]) -> Location | None
```

Return what lies under the point `xy` of the surface, or None.

`xy` is `(x, y)` in the surface's pixels from its top-left, any title bar the
renderer draws included. A `Location` names the stream whose pane is there,
with the point in that stream's image, or the reserved area of the surface's layout.
None is a margin, a gap between panes, a title bar, or a stream with no frame drawn
yet. Answered from the frame drawn last, on the calling thread, without waiting.

Refused on a renderer that does not publish where it draws: `layout` in
`capabilities`.

#### hit_test

```python
hit_test(xy: tuple[float, float]) -> Hit | None
```

Return what the point `xy` of the surface hits, as a `Hit`, or None.

`xy` is in the surface's pixels, as `locate` takes it. Answered from the
claims of the frame drawn last (see `Draw.claim`), from the same frame as
`locate`, on the calling thread, without waiting. Of the claims under the point,
an effect's wins over the frame's, then the one in the higher band, then the
smaller, then the later stream's, then the later. None is nothing claimed there, a
title bar, or no frame drawn yet.

The renderer records claims once the surface has been asked, by this or by
`locate`, or its input has been read: the first call answers None until the
frame it asks for is drawn.

Refused on a renderer without `hit_test` in `capabilities`.

#### swap_panes

```python
swap_panes(a: int, b: int) -> None
```

Exchange the panes of streams `a` and `b` in the surface's layout.

Where only one of the two has a pane, the other takes it. Each shows in its new pane
from the next frame drawn of it, and is not drawn in its old one meanwhile. The
layout's panes keep their places and sizes.

Refused for a surface created without a layout, for `a` equal to `b`, and for
two streams neither of which has a pane.

#### close_source

```python
close_source(source_id: int, reopen: bool = False)
```

Close (stop rendering) the given source, without closing the surface.

**Args:**

- **source_id**: The id of the source to close.
- **reopen**: If True, the source will be automatically reopened when a new frame belonging to the source is received. If False, the source will remain closed, ignoring any new frames unless explictly reopened via `open_source`. Default False.

#### open_source

```python
open_source(source_id: int)
```

Reopen a source which was closed via `close_source`.

After calling this method, the source may not reappear as soon as this method is
called. It will only reappear when the next frame belonging to the source is
received.

**Args:**

- **source_id**: The id of the source to reopen.

#### clear_state

```python
clear_state(source_id: int)
```

Clear any rendering state which persists between frames for the given source.

**Args:**

- **source_id**: The id of the source to clear the state of.

#### read_frame

```python
read_frame(rect=None, color_format='RGB') -> FrameRead
```

Ask for the frame the surface draws next, or the region `rect` of it.

Nothing is read back unless asked: each call reads one frame, a copy back to the
CPU that its caller pays for, and returns the `FrameRead` it arrives in.
`rect` is `(x, y, width, height)` in the surface's pixels, the whole surface
when None. A window's pixels are those `locate` takes; a title bar the
renderer draws is not part of the frame, and a rect reaching into it is refused.
`color_format` is the image's, `'RGB'` or `'BGR'`. A surface
with no new frame to draw answers with what it shows. Refused once the surface
has closed, and where the renderer does not read frames back: those that do list
`'readback'` in `capabilities`.

#### resize

```python
resize(width: int, height: int) -> None
```

Ask for the surface to be `width` x `height` logical pixels.

A window asks its window system, which has the last word: a window keeps a size
of its own while it is maximized or full screen, and stays within its minimum
size and the screen. A surface without a window takes the size as asked. Applied
before the next frame is drawn; `width` and `height` give the size it
was drawn at. Refused for a width or height that is not a positive int, and on a
renderer that does not list `resize` in `capabilities`.

#### pop_latest

```python
pop_latest() -> img.Image | None
```

Return the latest frame rendered.

Note any intermediary frames are discarded. To access all frames
without discarding any use pop() instead. (which may NotImplementedError)

**Returns:** `img.Image | None`: 1. The latest rendered frame 2. None, if no frames have been pushed since the last call

Raises:
    RuntimeError: If access to the contents of the surface was not exposed at
                  initialization.

#### push

```python
push(image: img.Image, objects: list[Object] | None = None, source_id: int = 0) -> None
```

Send the given image and corresponding objects and source id to the rendering queue.

The image may not be dropped and not rendered if the rendering thread cannot keep up.

**Args:**

- **image**: The image to render onto
- **objects**: The list of objects corresponding to the image, or None if there are no objects. The draw methods of the objects will be called by the rendering thread.
- **source_id**: The id of the source the image and objects belong to. This is used to determine which panel the image should be rendered in, and which layers belong to the source. Default is 0. An int of at least 0.

#### render

```python
render(image: img.Image, objects: list[Object] | None = None, source_id: int = 0) -> img.Image
```

Draw the given frame result and return the frame drawn, as an RGB image.

The frame is drawn in the surface's next update and returned whole, with the other
sources as they are drawn then. Offered on a surface exposed at creation, and on
any surface of a renderer that reads frames back (`'readback'` in
`capabilities`).

**Args:**

- **image**: The image to render onto
- **objects**: The list of objects corresponding to the image, or None if there are no objects. The draw methods of the objects will be called by the rendering thread.
- **source_id**: The id of the source the image and objects belong to. This is used to determine which panel the image should be rendered in, and which layers belong to the source. Default is 0.

**Returns:** `img.Image`: The surface's frame, drawn with the image provided.

**Raises:**

- **RuntimeError**: If the surface does not offer it; if the source is closed; if drawing the frame raises; or if the surface closes before it draws the frame.

#### save_output_video

```python
save_output_video(filename: str, fps: int) -> None
```

Save the output of the surface to a video file.

**Args:**

- **filename**: The path to the output video file.
- **fps**: The frames per second of the output video.

**Raises:**

- **RuntimeError**: If access to the contents of the surface was not exposed at initialization.

#### save_output_images

```python
save_output_images(directory: str) -> None
```

Save the output of the surface as a series of images.

**Args:**

- **directory**: The directory for the output images.

---

### Window

Created by `App.create_window` to display inference results.

A window is a `Surface` that is shown on screen: call it,
`window(image, objects)`, to draw a frame.

**Properties:**

- **`scale`** (`float`): Device pixels per logical pixel, as the window drew its last frame.
- **`is_closed`** (`bool`): True if the window has been closed.
- **`input_state`** (`InputState | None`): The window's newest `InputState`, read from any thread without waiting.

**Methods:**

#### show

```python
show(image: img.Image, objects: list[Object] | None = None, stream_id: int = 0)
```

Send a frame result to rendering queue for display in the window.

#### close

```python
close()
```

Close the window.

#### request_frame

```python
request_frame() -> None
```

Ask the window to draw a frame, as it does when anything it shows changes.

For a change the window cannot see, such as the state of an extension set from
another thread. Any thread may call it. Renderers that draw on a timer of their
own, OpenGL, draw it with their next frame.

#### events

```python
events(timeout: float | None = 0.0) -> list[InputEvent]
```

Return the window's input events since the last call, and remove them.

Pointer, scroll and key events, and `resize` and `close`, oldest first: see
`InputEvent`. `close` is the window's last event, whatever closed it. Any
thread may call it. With `timeout` it waits that many seconds for at least one,
and None waits until one comes; once the window has closed and its events are
taken it returns `[]` at once, so a loop over `events(timeout=None)` ends.

A window keeps its events from the first call on, and before it only its
`close`; of those, it keeps the newest 1024 unread, a move directly after
another replacing it. A renderer that reports no input, without `input` in
`capabilities`, returns `[]`, waiting with a timeout until the window
closes.

#### wait_for_close

```python
wait_for_close()
```

Block until the window has been closed.

This is useful for keeping the main thread alive while the window is open, to aid
visualization of the last frame. Returns at once for a window nobody can see,
which nothing would close: the null renderer's, or one rendered headless.

---

### capabilities

```python
capabilities(renderer: str = 'auto') -> Capabilities
```

Report what `renderer` can do, without creating a window.

`renderer` takes the same values as `create_display`; `'auto'` answers for
the renderer `'auto'` selects on this host.

Cached; call `capabilities.cache_clear()` to ask again. Vulkan on a host without
a Vulkan loader can present nothing and has no features.

---

### Capabilities

What a renderer can do, answerable before a window exists.

Get one from `capabilities`.
