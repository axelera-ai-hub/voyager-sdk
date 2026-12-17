#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""Cascade over raw detection rows, kept as numpy instead of result objects.

op.for_each places what its body builds in each item's box. Result objects
from op.ax_detection() carry that box; raw rows get it from op.to_boxes,
which says which columns hold it. Each item is then a BoxedRow: .bbox for the
cascade, .row for your own columns, untouched. op.crop_roi() with no argument
cuts the item's own box either way.

Pattern: detect -> NMS -> to_image_space -> to_boxes -> for_each(crop, classify)

Run:
    python cascade_raw_tensors.py street.jpg

Usage:
    python cascade_raw_tensors.py PATH [--display opencv|console|none|auto] [--no-wait]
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
            'cascade_raw_tensors', (args.window_width, args.window_height)
        )
        pipeline = op.seq(
            op.color_convert('RGB'),
            op.letterbox(640, 640),
            op.to_tensor(),
            op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
            op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(),
            # Rows stay numpy: [x0, y0, x1, y1, score, class_id], box in columns 0 to 3
            op.to_boxes(columns=(0, 1, 2, 3)),
            op.for_each(
                'classifications',
                op.crop_roi(),
                op.resize(size=256, half_pixel_centers=True),
                op.center_crop((224, 224)),
                op.to_tensor(),
                op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                op.load(f'{MODEL_DIR}/squeezenet1.0-imagenet.axm'),
                op.softmax(),
                op.ax_classification(class_id_type=op.ImagenetClasses),
                op.top_k(k=1),
            ),
        )

        for img in cv.create_source(args.input):
            if vis.is_closed:
                break

            img = op.color_convert('BGR')(img)
            result = pipeline(img)
            detections = [
                op.DetectedObject(
                    bbox=item.bbox,
                    score=float(item.row[4]),
                    class_id=op.CocoClasses(int(item.row[5])),
                )
                for item in result.input
            ]
            vis(img, detections)
        # Headless backend ('none') never sets is_closed -- wait_for_close
        # would block forever -- so skip the wait there even when --wait is set.
        if args.wait and args.display != "none":
            vis.wait_for_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Cascade over raw detection rows, kept as numpy instead of result objects.'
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
