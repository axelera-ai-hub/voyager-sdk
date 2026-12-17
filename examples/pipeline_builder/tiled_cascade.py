#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""Tiled pose detection, then a classifier on every person it found.

op.for_each sits after op.tiled, never inside it. Inside the block the tile
merge has not run yet, so a person truncated at a tile boundary is still two
detections and would pay for the second stage twice. op.tiled refuses an
op.for_each child for that reason.

The second stage needs no tiling: a person crop is already the right scale
for a classifier. Where it does, wrap it in op.tiled too. A block whose
input is smaller than its tile collapses to a single tile, so nesting one
needs no size test.

Run:
    python tiled_cascade.py crowd.mp4

Usage:
    python tiled_cascade.py PATH [--display opencv|console|none|auto] [--no-wait]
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
        vis = visualizer.create_window('tiled_cascade', (args.window_width, args.window_height))
        person_classifier = op.seq(
            op.color_convert('RGB'),
            op.resize(size=256, half_pixel_centers=True),
            op.center_crop((224, 224)),
            op.to_tensor(),
            op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            op.load(f'{MODEL_DIR}/squeezenet1.0-imagenet.axm'),
            op.softmax(),
            op.ax_classification(class_id_type=op.ImagenetClasses),
            op.top_k(k=1),
        )
        pose_detector = op.seq(
            op.color_convert('RGB'),
            op.letterbox(640, 640),
            op.to_tensor(),
            op.load(f'{MODEL_DIR}/yolov8lpose-coco-onnx.axm'),
            op.decode_pose(algo='yolov8', num_keypoints=17),
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(keypoint_cols=range(6, 57, 3)),
            op.ax_pose(),
        )
        pipeline = op.seq(
            op.tiled(pose_detector, size=640, overlap=0.1),
            op.for_each('classes', op.crop_roi(property='bbox'), person_classifier),
        )

        for img in cv.create_source(args.input):
            if vis.is_closed:
                break

            result = pipeline(img)
            for pose, classified in zip(result.input, result.classes):
                print(f'  person {pose.bbox.xyxy()} -> {classified[0].class_id.name}')
            vis(img, result.input)
        # Headless backend ('none') never sets is_closed -- wait_for_close
        # would block forever -- so skip the wait there even when --wait is set.
        if args.wait and args.display != "none":
            vis.wait_for_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Tiled pose detection, then a classifier on every person it found.'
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
