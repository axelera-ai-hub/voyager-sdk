#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""Tiled pose on raw rows, which needs someone to say where the keypoints are.

Same idea as tiled_detection_raw, one skeleton per survivor instead of one
per detection per tile, but the rows are 57 columns wide and only 6 of them
are the box. Composing the other 51 as if they were opaque would leave every
skeleton in the coordinates of the tile it was found in.

op.decode_pose says where they are: its point_columns property names the
columns that hold the x of a keypoint. Pass it to both stages that move
coordinates, op.to_image_space(keypoint_cols=) and op.tiled(point_columns=),
and they move the keypoints through the same arithmetic as the box. Neither
reads it for you, so a decoder of your own works the same way.

Run:
    python tiled_pose_raw.py crowd.mp4

Usage:
    python tiled_pose_raw.py PATH [--display opencv|console|none|auto] [--no-wait]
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
        vis = visualizer.create_window('tiled_pose_raw', (args.window_width, args.window_height))
        pose = op.decode_pose(algo='yolov8', num_keypoints=17)
        poser = op.seq(
            op.color_convert('RGB'),
            op.letterbox(640, 640),
            op.to_tensor(),
            op.load(f'{MODEL_DIR}/yolov8npose-coco.axm'),
            pose,
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(keypoint_cols=pose.point_columns),
        )
        pipeline = op.seq(
            op.tiled(poser, size=640, overlap=0.1, point_columns=pose.point_columns),
            op.ax_pose(),
        )

        for img in cv.create_source(args.input):
            if vis.is_closed:
                break

            poses = pipeline(img)
            vis(img, poses)
        # Headless backend ('none') never sets is_closed -- wait_for_close
        # would block forever -- so skip the wait there even when --wait is set.
        if args.wait and args.display != "none":
            vis.wait_for_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Tiled pose on raw rows, which needs someone to say where the keypoints are.'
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
