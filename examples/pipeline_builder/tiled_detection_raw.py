#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""Tiled detection on raw rows, wrapping into objects once at the end.

A tiled body does not have to end in a result operator. If it emits plain
detection rows, the block's fan-in reconciles those directly, and the objects
are built once over the survivors instead of once per tile. That is the whole
reason to do it: at 8K with 16 tiles, per-tile object construction is the
largest remaining host cost in the block.

A plain detection needs no explanation, because its six columns are the
[x1, y1, x2, y2, score, class] row of op.nms and the detection decoders.
Anything wider does, and the block refuses rather than guessing, since a
keypoint composed as if it were opaque comes back looking plausible and
wrong. See tiled_pose_raw for the two ways to explain it.

Run:
    python tiled_detection_raw.py crowd.mp4

Usage:
    python tiled_detection_raw.py PATH [--display opencv|console|none|auto] [--no-wait]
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
        vis = visualizer.create_window(
            'tiled_detection_raw', (args.window_width, args.window_height)
        )
        detector = op.seq(
            op.color_convert('RGB'),
            op.letterbox(640, 640),
            op.to_tensor(),
            op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
            op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(),
        )
        pipeline = op.seq(
            op.tiled(detector, size=640, overlap=0.1),
            op.ax_detection(class_id_type=op.CocoClasses),
        )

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
        description='Tiled detection on raw rows, wrapping into objects once at the end.'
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
