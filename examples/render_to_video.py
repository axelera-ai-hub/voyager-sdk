#!/usr/bin/env python
# Copyright Axelera AI, 2025
"""Render an inference stream of two sources and save it to a video file.

This demo shows how to:
  * Save a composite output video of multiple input sources
  * Read rendered frames back with Surface.render, on any renderer
  * Write 600 frames to a file with cv2 at source 0's frame rate, or 30 fps for a source
    that sets none (10 seconds at 60fps)
"""

from __future__ import annotations

import os
import sys

if __name__ == '__main__':
    # Application Framework is not a package, so add it to the path to import it
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from axelera.app import create_inference_stream, display, config
from axelera.runtime2 import img

framework = config.env.framework
NETWORK = "yolov5m-v7-coco-tracker"
SOURCES = [
    str(framework / "media/h265/traffic2_480p.mp4@60"),
    str(framework / "media/h265/traffic3_480p.mp4@60"),
]
SURFACE_SIZE = (848 * 2, 480)
FRAMES = 600


import cv2


def inference_worker(surface: display.Surface, stream):
    '''Write one video frame per frame of source 0, showing every source as it is then.'''
    try:
        fps = stream.sources[0].fps
        if fps <= 0:
            # 0 or -1 for a source whose rate the stream cannot read, such as a camera or an
            # image directory without '@<fps>'; a video file reports its own rate
            fps = 30
        print(f"Source 0 FPS: {fps}")
        cc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter("output.mp4", cc, fps, SURFACE_SIZE)
        if not writer.isOpened():
            raise RuntimeError(f"cannot open output.mp4 for writing at {fps} fps")
        try:
            written = 0
            for frame_result in stream:
                args = (frame_result.image, frame_result.meta, frame_result.stream_id)
                if frame_result.stream_id != 0:
                    surface.push(*args)
                    continue
                # The OpenGL renderer returns a different image type; from_any takes either
                rendered = img.Image.from_any(surface.render(*args))
                writer.write(rendered.convert('BGR').to_numpy())
                written += 1
                if written >= FRAMES:
                    break
        finally:
            writer.release()
    finally:
        stream.stop()


def main():
    stream = create_inference_stream(network=NETWORK, sources=SOURCES)
    with display.App(renderer=True) as app:
        surface = app.create_surface(SURFACE_SIZE)
        # surface.render() returns once the frame is drawn, and app.run() below drives the
        # renderer on this thread, so the stream runs on a worker thread.
        app.start_thread(inference_worker, (surface, stream), name="InferenceThread")
        app.run(interval=1 / 60)


if __name__ == "__main__":
    main()
