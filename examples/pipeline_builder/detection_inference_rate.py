#!/usr/bin/env python3
# Copyright Axelera AI, 2026
"""YOLOv8 detection with inference running slower than the video.

The video plays at the source's rate and every frame is drawn.  Inference runs
on one frame in six; the frames between are drawn with the most recent boxes.
So lowering the inference rate costs overlay freshness and never costs frames,
which is the point: a viewer sees smooth video with boxes that update six times
less often, rather than a six-times-slower video.

Raise ``every`` when the model cannot keep up with the source, or to spend less
of the device on one stream of several.  ``every=1`` runs on every frame and is
the default.  Pass ``target_fps=`` instead when the cap has to track wall time
rather than frame count.

For two consumers at two rates off one source, give each its own gate; ``Par``
needs no change and every frame stays drawable on both branches::

    op.par(
        op.inference_rate(pipeline=detections, every=1),
        op.inference_rate(pipeline=segments, every=6),
    )

Usage:
    python detection_inference_rate.py PATH [--display opencv|console|none|auto] [--no-wait]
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
            'detection_inference_rate', (args.window_width, args.window_height)
        )
        detections = op.seq(
            op.color_convert('RGB'),
            # YOLO preprocessing: letterbox maintains aspect ratio unlike resize
            op.letterbox(640, 640),
            op.to_tensor(),
            # Detection postprocessing: decode -> NMS -> to_image_space -> DetectedObject
            op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
            op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
            op.nms(iou_threshold=0.45, max_boxes=300),
            op.to_image_space(),
            op.ax_detection(class_id_type=op.CocoClasses),
        )
        gate = op.inference_rate(pipeline=detections, every=6)

        for img in cv.create_source(args.input):
            if vis.is_closed:
                break
            vis(img, gate(img))

        print(f'  inference ran on {gate.inferred} frames, held {gate.held}')
        # Headless backend ('none') never sets is_closed -- wait_for_close
        # would block forever -- so skip the wait there even when --wait is set.
        if args.wait and args.display != "none":
            vis.wait_for_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='YOLOv8 detection with inference running slower than the video.'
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
