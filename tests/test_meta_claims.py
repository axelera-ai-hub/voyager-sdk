# Copyright Axelera AI, 2026
"""What the metas' boxes claim on a draw, for hit-testing."""
import contextlib
import dataclasses
from types import SimpleNamespace

import numpy as np

from axelera.app.config import RenderConfig
from axelera.app.meta import (
    AxMeta,
    AxTaskMeta,
    ClassificationMeta,
    ClassifiedObject,
    DetectedObject,
    ObjectDetectionMeta,
    TrackedObject,
    TrackerMeta,
)
from axelera.app.meta.base import draw_bounding_boxes


class _Draw:
    """A draw that takes no claims. Records, for each box and polygon, the object it is
    drawn claiming for, None for nothing."""

    options = SimpleNamespace(
        bbox_label_format='{label} {scorep:.0f}%',
        bbox_class_colors={},
        show_bounding_boxes=True,
        tracker_label_format='{label} {track_id}',
        show_trajectory=False,
    )
    image_size = (640, 480)
    claimant = None

    def __init__(self):
        self.claims = []

    def labelled_box(self, p1, p2, text, color):
        self.claims.append(self.claimant)

    def labelled_polygon(self, points, text, color):
        self.claims.append(self.claimant)


class _ClaimingDraw(_Draw):
    """A draw whose boxes and polygons claim for the object of the innermost ``claiming``."""

    @contextlib.contextmanager
    def claiming(self, obj):
        previous, self.claimant = self.claimant, obj
        try:
            yield
        finally:
            self.claimant = previous


def _drawn(key, meta, draw_type=_ClaimingDraw):
    container = AxMeta('image')
    container.set_render_config(RenderConfig())
    container.add_instance(key, meta)
    draw = draw_type()
    container.draw(draw)
    return draw.claims


def _detections():
    return ObjectDetectionMeta(
        np.array([[10, 20, 50, 60], [100, 120, 150, 160]], np.float32),
        np.array([0.9, 0.4]),
        np.array([0, 1], np.int32),
    )


def _tracks():
    history = {
        5: np.array([[10, 20, 50, 60]]),
        9: np.array([[0, 0, 0, 0]]),
        11: np.array([[1, 2, 3, 4]]),
    }
    return TrackerMeta(tracking_history=history, class_ids=[0, 1, 2])


def _classifications():
    meta = ClassificationMeta()
    meta.add_result([3], [0.8])
    return meta


def test_a_detections_boxes_claim_for_each_detected_object():
    meta = _detections()
    claims = _drawn('detections', meta)
    first, second = meta.objects
    assert claims == [first, second]
    assert isinstance(first, DetectedObject) and first.box.tolist() == [10, 20, 50, 60]


def test_each_track_claims_for_its_tracked_object():
    meta = _tracks()
    claims = _drawn('tracks', meta)
    five, _nine, eleven = meta.objects
    assert claims == [five, eleven], 'nothing for a zero box'
    assert isinstance(five, TrackedObject) and (five.track_id, eleven.track_id) == (5, 11)


def test_a_classifications_box_claims_for_its_classified_object():
    meta = _classifications()
    claims = _drawn('classes', meta)
    (classified,) = meta.objects
    assert claims == [classified]
    assert isinstance(classified, ClassifiedObject)


def test_a_box_added_after_the_objects_were_read_claims_for_the_meta():
    meta = _classifications()
    (first,) = meta.objects
    meta.add_result([5], [0.6])
    assert _drawn('classes', meta) == [first, meta]


@dataclasses.dataclass(frozen=True)
class _ClaimTestBoxes(AxTaskMeta):
    """Boxes from a meta type with no Object."""

    boxes: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 4)))
    scores: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))

    def draw(self, draw):
        draw_bounding_boxes(self, draw)


@dataclasses.dataclass(frozen=True)
class _ClaimTestLabel(AxTaskMeta):
    """A meta that draws one labelled box of its own."""

    def draw(self, draw):
        draw.labelled_box((1, 2), (3, 4), 'mine', (255, 0, 0, 255))


def test_a_meta_without_an_object_type_claims_its_boxes_for_itself():
    meta = _ClaimTestBoxes(np.array([[10, 20, 50, 60]]), np.array([0.5]))
    assert _drawn('boxes', meta) == [meta]


def test_any_other_built_in_box_a_task_meta_draws_claims_for_the_task_meta():
    meta = _ClaimTestLabel()
    assert _drawn('mine', meta) == [meta]


def test_the_metas_draw_on_a_draw_that_takes_no_claims():
    assert _drawn('detections', _detections(), _Draw) == [None, None]
    assert _drawn('tracks', _tracks(), _Draw) == [None, None]
    assert _drawn('classes', _classifications(), _Draw) == [None]
    assert _drawn('mine', _ClaimTestLabel(), _Draw) == [None]
