#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""YOLOv8 detection over a tile grid, for small objects in a large frame.

A 4K or 8K frame letterboxed straight into a 640 model is downscaled about
12x, so a person 200 pixels tall arrives at 17 and is lost. op.tiled runs
the same pipeline over overlapping crops at source resolution, then merges
what comes back into one list in frame coordinates.

size is a crop size in SOURCE pixels, not the model input size. It is the
knob that trades small-object recall against inferences per frame: on 8K,
size=1920 is a 5x3 grid plus the full frame, so 16 inferences, while
size=640 is a 14x8 grid plus the full frame, so 113. Raise it for 4K and 8K
input.

Run:
    python tiled_detection.py crowd.mp4

Usage:
    python tiled_detection.py PATH [--display opencv|console|none|auto] [--no-wait]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from axelera.runtime import op, cv, display

# Populate this directory once with the .axm files referenced below
# (`axdownloadmodel --axm <name>` inside this directory).
MODEL_DIR = str(Path.home() / ".cache" / "axelera" / "runtime2")


def main(args):
    with display.App(renderer=args.display) as visualizer:
        vis = visualizer.create_window('tiled_detection', (args.window_width, args.window_height))
        detector = op.seq(
            op.color_convert('RGB'),
            op.letterbox(640, 640),
            op.to_tensor(),
            op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
            op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
            # Per tile, over the full candidate set, in the native kernel.
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(),
            op.ax_detection(class_id_type=op.CocoClasses),
        )
        pipeline = op.tiled(detector, size=640, overlap=0.1)

        for img in cv.create_source(args.input):
            if vis.is_closed:
                break

            detections = pipeline(img)
            vis(img, detections)
        # Headless backend ('none') never sets is_closed -- wait_for_close
        # would block forever -- so skip the wait there even when --wait is set.
        if args.wait and args.display != "none":
            vis.wait_for_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='YOLOv8 detection over a tile grid, for small objects in a large frame.'
    )
    parser.add_argument("input", help="Image or video file to process")
    parser.add_argument(
        "--display",
        choices=["none", "opencv", "vulkan", "console", "iterm2", "auto"],
        default="auto",
        help="Display backend (default: auto)",
    )
    parser.add_argument("--window-width", type=int, default=800)
    parser.add_argument("--window-height", type=int, default=500)
    parser.add_argument(
        "-w",
        "--wait",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the window open after processing until the user closes "
        "it (default). Use --no-wait to exit as soon as the input ends; "
        "useful for batch/video runs where you do not need to inspect "
        "the final frame.",
    )
    parser.add_argument(
        "--backend",
        choices=["ffmpeg", "opencv"],
        default="ffmpeg",
        help="Video decode backend passed to cv.create_source (default: %(default)s)",
    )
    main(parser.parse_args())
