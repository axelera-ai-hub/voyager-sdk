#!/usr/bin/env python
# Copyright Axelera AI, 2026
#
# Asynchronous execution example for the axelera.runtime API (Executor v2).
#
# A model instance loaded with async_mode=True accepts run_async(), which
# returns as soon as the inference is submitted and calls a callback when that
# inference completes. Several submissions can be in flight on one instance at
# once, so a single thread keeps every AIPU core busy: no worker threads, and,
# unlike double buffering, each result belongs to the frame that produced it.
#
#   max_inflight  how many submissions the device works on at once per instance
#   max_pending   how many may be submitted but not yet completed per instance;
#                 each needs its own input and output buffers until it completes
#
# Usage (axdownloadmodel --axm resnet50-imagenet fetches the model):
#   python axruntime_async.py resnet50-imagenet.axm images/ --repeat 10
#   python axruntime_async.py resnet50-imagenet.axm images/ --repeat 10 --max-pending 1
#
from __future__ import annotations

import argparse
import collections
import functools
import logging
from logging import getLogger
import os
from pathlib import Path
import queue
import sys
import time

from axelera.runtime import Context, TensorInfo
from axelera.runtime.axruntime import Result
import cv2  # noqa
import numpy as np

LOG = getLogger(__name__)

# ImageNet normalization parameters (model-specific)
mean = [0.485, 0.456, 0.406]
stddev = [0.229, 0.224, 0.225]

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)

parser.add_argument(
    "path",
    type=str,
    help="Path to an ImageNet classification model: an .axm, or a model.json",
)
parser.add_argument(
    "input_paths", type=Path, nargs='+', help="Path(s) to images or directories containing images"
)
parser.add_argument("--aipu-cores", type=int, default=4, help="Number of AIPU cores to use")
_DEFAULT_LABELS = os.path.relpath(Path(__file__).resolve().parent.parent / "imagenet-labels.txt")
parser.add_argument(
    "--labels",
    type=Path,
    default=_DEFAULT_LABELS,
    help="Path to text file containing labels (default:%(default)s)",
)
parser.add_argument(
    '--repeat',
    type=int,
    default=1,
    help='Number of times to repeat the input paths (for performance testing)',
)
parser.add_argument(
    '--max-inflight',
    type=int,
    default=0,
    help='Device-side in-flight limit per instance, 0 for the runtime default',
)
parser.add_argument(
    '--max-pending',
    type=int,
    default=2,
    help='Submitted-but-not-completed limit per instance (default:%(default)s)',
)
parser.add_argument(
    "-v",
    "--verbose",
    default=0,
    action="count",
    help="be more verbose; use repeatedly for more info",
)


@functools.lru_cache()
def _preproc_cacheable(image_path: Path, unpadded_shape, scale, zero_point, padding):
    # Cache preprocessing results by path - useful when --repeat > 1
    batch, height, width, _ = unpadded_shape
    image = cv2.imread(image_path)
    # Note: this is a simplified resize; proper ImageNet preprocessing uses
    # resize-to-256 then center-crop-to-224 for best accuracy
    image = cv2.resize(image, (width, height))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32)
    image = image / 255.0
    image = image - np.array(mean)
    image = image / np.array(stddev)
    # Quantize float32 → int8 using TensorInfo parameters
    quantized = np.round(image / scale + zero_point).clip(-128, 127).astype(np.int8)
    # Pad for hardware alignment (skip batch dimension)
    padded = np.pad(quantized, padding[1:], mode="constant", constant_values=zero_point)
    if batch > 1:
        padded = np.repeat(padded[np.newaxis, ...], batch, axis=0)
    return padded


def _preproc(image_path: Path, info: TensorInfo):
    return _preproc_cacheable(
        image_path, info.unpadded_shape, info.scale, info.zero_point, tuple(info.padding)
    )


def _postproc(
    frame_no: int,
    count: int,
    image_path: Path,
    output: np.array,
    labels: list[str],
    info: TensorInfo,
):
    '''Top-1 classification postprocessing for ImageNet models.'''
    # Depad then dequantize: int8 → float32
    out = output[tuple(slice(b, -e if e else None) for b, e in info.padding)]
    # A submission repeats one frame across the batch, so read the first.
    out = out[0].reshape(-1)
    out = (out.astype(np.float32) - info.zero_point) * info.scale

    cls = np.argmax(out)
    label = labels[cls] if cls < len(labels) else " (no label)"
    score = out[cls]
    if frame_no < 20 or frame_no > count - 20:  # avoid spamming stdout for large batches
        print(f"{frame_no:-5d}/{count}: {image_path} : classified as {cls=} {label=} {score=}%")


def _get_inputs(input_paths: list[Path]) -> collections.abc.Generator[Path, None, None]:
    for input_path in input_paths:
        if not input_path.exists():
            raise FileNotFoundError(input_path)

    for input_path in input_paths:
        if input_path.is_dir():
            for image_path in input_path.glob("*"):
                yield image_path
        else:
            yield input_path


def run_model(
    model_path: Path,
    aipu_cores: int,
    input_paths: list[Path],
    labels: list[str],
    max_inflight: int,
    max_pending: int,
):
    with Context() as ctx:
        model = ctx.load_model(model_path)

        input_infos, output_infos = model.inputs(), model.outputs()
        output_shapes = [i.shape for i in output_infos]
        assert len(output_shapes) == 1, "Only one output shape supported"
        assert output_shapes[0][1:-1] == (1, 1), "Only 1000 classes supported"
        batch_size = input_infos[0].shape[0]

        input_paths = list(_get_inputs(input_paths))
        num_instances = max(1, min(aipu_cores, len(input_paths)) // batch_size)
        if aipu_cores % batch_size:
            LOG.warning(
                f"Number of AIPU cores ({aipu_cores}) is not a multiple of batch size ({batch_size})"
            )

        connections = [ctx.device_connect(None, batch_size) for _ in range(num_instances)]
        LOG.info(f"Creating {num_instances} model instances each with batch size of {batch_size}")
        instances = [
            c.load_model_instance(
                model,
                num_sub_devices=batch_size,
                aipu_cores=batch_size,
                async_mode=True,  # Key difference from basic usage
                max_inflight=max_inflight,
                max_pending=max_pending,
            )
            for c in connections
        ]

        # A submission's buffers belong to the device until its callback runs,
        # so each outstanding submission needs its own set. A slot is one set,
        # tied to one instance; max_pending slots per instance (at least one when
        # the runtime chooses), so a submit never exceeds what it will queue.
        slots = [
            (
                instance,
                [np.zeros(t.shape, np.int8) for t in input_infos],
                [np.zeros(t.shape, np.int8) for t in output_infos],
            )
            for _ in range(max(1, max_pending))
            for instance in instances
        ]
        free = queue.Queue()
        for slot in range(len(slots)):
            free.put(slot)
        # The callback runs on a runtime thread. Do only bookkeeping there and
        # leave postprocessing to the main thread.
        done = queue.Queue()

        count = len(input_paths)
        frames = enumerate(input_paths)
        completed = submitted = received = 0

        start = time.perf_counter()
        try:
            while completed < count:
                # Keep every free slot submitted. Completions can arrive out of
                # order across instances, so each callback carries its own frame.
                while not free.empty() and (frame := next(frames, None)):
                    slot = free.get()
                    instance, inputs, outputs = slots[slot]
                    frame_no, image_path = frame
                    inputs[0][:] = _preproc(image_path, input_infos[0])

                    def on_complete(result, frame_no=frame_no, path=image_path, slot=slot):
                        done.put((frame_no, path, slot, result))

                    instance.run_async(inputs, outputs, on_complete)
                    submitted += 1

                frame_no, image_path, slot, result = done.get()
                received += 1
                if result.value != Result.SUCCESS:
                    raise RuntimeError(f"Inference of {image_path} failed: {result}")
                _postproc(frame_no, count, image_path, slots[slot][2][0], labels, output_infos[0])
                free.put(slot)
                completed += 1
        finally:
            duration = time.perf_counter() - start
            print(
                f"Processed {completed} images in {duration:.2f}s, {completed / duration:.1f} images/s"
            )
            # Instances must not be released with work still on the device,
            # which is writing into our output buffers.
            for _ in range(submitted - received):
                done.get()


def main(args: argparse.Namespace):
    levels = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}
    desired = levels.get(args.verbose, logging.DEBUG)
    logging.basicConfig(level=desired)

    model_path = Path(args.path)
    labels = args.labels.read_text().splitlines()
    if model_path.is_dir():
        model_path /= "model.json"
    try:
        input_paths = args.input_paths * args.repeat
        run_model(
            model_path,
            args.aipu_cores,
            input_paths,
            labels,
            args.max_inflight,
            args.max_pending,
        )
    except Exception as e:
        if args.verbose:
            raise
        print(f'FAIL: {e}')
        return 1
    else:
        return 0


def entrypoint_main():
    args = parser.parse_args()
    try:
        return main(args)
    except RuntimeError as e:
        if args.verbose:
            raise
        return f'ERROR: {e}'


if __name__ == '__main__':
    sys.exit(entrypoint_main())
