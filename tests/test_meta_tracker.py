# Copyright Axelera AI, 2024

import itertools

import numpy as np

from axelera.app import utils
from axelera.app.meta import TrackedObject, TrackerMeta


def test_tracker_meta_objects():
    tracking_history = {1: [0, 1], 2: [2, 3]}
    class_ids = [1, 2]
    labels = utils.FrozenIntEnum("TestDataset", zip(["person", "car", "bus"], itertools.count()))

    meta = TrackerMeta(tracking_history, class_ids, labels=labels)
    tracked_objects = meta.objects
    assert len(tracked_objects) == 2
    assert isinstance(tracked_objects[0], TrackedObject)
    assert tracked_objects[0].track_id == 1
    assert tracked_objects[0].history == [0, 1]
    assert tracked_objects[0].class_id == 1
    assert tracked_objects[0].label == labels.car
    assert tracked_objects[0].label.name == "car"
    assert tracked_objects[0].is_car
    assert not tracked_objects[0].is_person
    assert not tracked_objects[0].is_bus
    assert isinstance(tracked_objects[1], TrackedObject)
    assert tracked_objects[1].track_id == 2
    assert tracked_objects[1].history == [2, 3]
    assert tracked_objects[1].class_id == 2
    assert tracked_objects[1].label == labels.bus
    assert tracked_objects[1].label.name == "bus"
    assert not tracked_objects[1].is_car
    assert not tracked_objects[1].is_person
    assert tracked_objects[1].is_bus


def test_tracker_meta_decode_simple():
    track_id = 7
    class_id = 2
    boxes = np.array([[10, 20, 30, 40]], dtype=np.int32)

    track_data = (
        np.array([class_id], dtype=np.int32).tobytes()
        + np.array([len(boxes)], dtype=np.int32).tobytes()
        + boxes.astype(np.int32).tobytes()
        + np.array([0], dtype=np.int32).tobytes()
        + np.array([0], dtype=np.int32).tobytes()
    )

    meta = TrackerMeta.decode({f'track_{track_id}': track_data})

    assert list(meta.tracking_history.keys()) == [track_id]
    np.testing.assert_array_equal(meta.tracking_history[track_id], boxes)
    assert meta.class_ids == [class_id]


def test_tracked_object_appearance_embedding():
    from axelera.app.meta.classification import EmbeddingsMeta
    from axelera.app.meta.tracker import APPEARANCE_KEY

    appearance = EmbeddingsMeta()
    appearance.add_results(np.array([0.6, 0.8], dtype=np.float32))
    meta = TrackerMeta(
        {1: [0, 1], 2: [2, 3]},
        [0, 0],
        frame_object_meta={APPEARANCE_KEY: {1: appearance}},
    )
    first, second = meta.objects
    np.testing.assert_allclose(first.appearance_embedding, [0.6, 0.8])
    assert second.appearance_embedding is None


def _track_bytes(class_id, boxes):
    return (
        np.array([class_id, len(boxes)], dtype=np.int32).tobytes()
        + np.asarray(boxes, dtype=np.int32).tobytes()
        + np.array([0, 0], dtype=np.int32).tobytes()
    )


def test_tracker_meta_decodes_merged_ids():
    """The tracker element sends (track id, replaced id) pairs under 'merged_from'."""
    data = {
        'track_7': _track_bytes(2, [[10, 20, 30, 40]]),
        'track_9': _track_bytes(0, [[50, 60, 70, 80]]),
        'merged_from': np.array([7, 3, 7, 4], dtype=np.int32).tobytes(),
    }
    meta = TrackerMeta.decode(data)
    by_id = {obj.track_id: obj for obj in meta.objects}
    assert by_id[7].merged_from == [3, 4]
    assert by_id[9].merged_from == []
    assert meta.merge_events == [(3, 7), (4, 7)]


def test_tracker_meta_without_merged_ids():
    meta = TrackerMeta.decode({'track_7': _track_bytes(2, [[10, 20, 30, 40]])})
    assert meta.objects[0].merged_from == []
    assert meta.merge_events == []
