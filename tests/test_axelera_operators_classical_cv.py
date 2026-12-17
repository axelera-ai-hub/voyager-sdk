# Copyright Axelera AI, 2026

import gc
import json
from pathlib import Path
import re

import pytest

from axelera.app.operators.classical_cv import _OCSORT_PARAM_TYPES, Tracker


class _Gst:
    def __init__(self):
        self.axinplace_options = []

    def axinplace(self, lib, options='', **kwargs):
        self.axinplace_options.append(options)


def _tracker_options(**kwargs):
    tracker = Tracker(bbox_task_name='detections', **kwargs)
    tracker.task_name = 'tracker'
    gst = _Gst()
    tracker.build_gst(gst, '')
    return gst.axinplace_options[-1]


def test_tracker_reports_embedding_only_when_asked():
    assert 'report_embedding' not in _tracker_options(embeddings_task_name='reid')
    assert 'report_embedding:1;' in _tracker_options(
        embeddings_task_name='reid', report_embedding=True
    )


def test_tracker_report_embedding_needs_embeddings():
    with pytest.raises(AssertionError, match='report_embedding needs embeddings_task_name'):
        Tracker(bbox_task_name='detections', report_embedding=True)


@pytest.mark.parametrize('algorithm', ['bytetrack', 'sort', 'tracktrack'])
def test_tracker_report_embedding_needs_ocsort(algorithm):
    with pytest.raises(AssertionError, match='report_embedding needs algorithm oc-sort'):
        Tracker(
            bbox_task_name='detections',
            embeddings_task_name='reid',
            algorithm=algorithm,
            report_embedding=True,
        )


@pytest.mark.filterwarnings('error::pytest.PytestUnraisableExceptionWarning')
def test_tracker_rejected_in_post_init_is_destroyed_cleanly():
    with pytest.raises(AssertionError, match='Only'):
        Tracker(bbox_task_name='detections', algorithm='not-a-tracker')
    gc.collect()


def test_tracker_accepts_the_memory_bank_settings():
    Tracker(
        bbox_task_name='detections',
        algo_params={'rec_track_min_hits': 20, 'rec_merge_keep_most_hits_id': True},
    )


@pytest.mark.parametrize(
    'param, value, expected',
    [
        ('rec_merge_keep_most_hits_id', 1, 'must be a bool, got 1'),
        ('enable_id_recovery', 1, 'must be a bool, got 1'),
        ('rec_track_min_hits', 10.0, 'must be an int, got 10.0'),
        ('max_age', True, 'must be an int, got True'),
        ('max_age', '30x', "must be an int, got '30x'"),
        ('class_aware', 1, 'must be a bool, got 1'),
    ],
)
def test_tracker_rejects_an_ocsort_parameter_of_the_wrong_type(param, value, expected):
    """The step raises at load: the C++ tracker is built on the first frame, too late."""
    with pytest.raises(ValueError, match=f"'{param}' {expected}"):
        Tracker(bbox_task_name='detections', algo_params={param: value})


def test_tracker_accepts_an_int_for_an_ocsort_float_parameter():
    Tracker(
        bbox_task_name='detections',
        algo_params={'iou_threshold': 1, 'rec_track_merge_lap_thresh': 0},
    )


def test_ocsort_param_types_match_the_cpp_tracker():
    """The YAML check and TrackerFactory.cpp must agree on every OC-SORT parameter's type."""
    cpp = (Path(__file__).resolve().parents[1] / 'trackers/src/TrackerFactory.cpp').read_text()
    cpp_types = {'bool': bool, 'int': int, 'float': float, 'std::string': str}
    read_in_cpp = {
        name: cpp_types[t]
        for t, name in re.findall(r'GetCheckedParamOrDefault<([\w:]+)>\(\s*params,\s*"(\w+)"', cpp)
    }
    # The image size is filled in from the video, return_all_states is an op.Tracker option.
    not_in_yaml = {'img_width', 'img_height', 'return_all_states'}
    assert {k: v for k, v in read_in_cpp.items() if k not in not_in_yaml} == _OCSORT_PARAM_TYPES
    assert not_in_yaml <= read_in_cpp.keys()


def _algo_params_written(**algo_params):
    """The algo_params the tracker step hands to the GStreamer element."""
    tracker = Tracker(bbox_task_name='detections', algo_params=algo_params)
    tracker.task_name = 'tracker'
    gst = _Gst()
    tracker.build_gst(gst, '')
    # The step deletes the file when it is collected, so read it while `tracker` lives.
    path = re.search(r'algo_params_json:([^;]+);', gst.axinplace_options[-1]).group(1)
    with open(path) as f:
        return json.load(f)


def test_tracker_passes_class_groups_as_text():
    written = _algo_params_written(class_aware=True, class_groups='2,3,5,7')
    assert written == {'class_aware': True, 'class_groups': '2,3,5,7'}
    # YAML reads a lone id as a number; the tracker would reject one.
    assert _algo_params_written(class_aware=True, class_groups=7)['class_groups'] == '7'


def test_tracker_class_groups_needs_class_aware():
    with pytest.raises(ValueError, match='class_groups needs class_aware'):
        Tracker(bbox_task_name='detections', algo_params={'class_groups': '2,3,5,7'})
    # Empty is the default, which the C++ tracker and op.Tracker accept without class_aware.
    Tracker(bbox_task_name='detections', algo_params={'class_groups': ''})


@pytest.mark.parametrize('value', [True, 1.5])
def test_tracker_rejects_class_groups_that_is_not_text_or_an_id(value):
    with pytest.raises(ValueError, match=f"'class_groups' must be a string, got {value!r}"):
        Tracker(
            bbox_task_name='detections', algo_params={'class_aware': True, 'class_groups': value}
        )


@pytest.mark.parametrize(
    'algorithm, param',
    [('bytetrack', 'track_buffer'), ('sort', 'maxAge'), ('tracktrack', 'alpha')],
)
def test_tracker_rejects_text_for_a_number(algorithm, param):
    """algo_params takes text for class_groups; a number written as text is still an error."""
    with pytest.raises(ValueError, match=f"{algorithm} parameter '{param}' must be a number"):
        Tracker(bbox_task_name='detections', algorithm=algorithm, algo_params={param: '30x'})


def test_tracker_takes_text_for_tracktrack_dataset_type():
    Tracker(
        bbox_task_name='detections', algorithm='tracktrack', algo_params={'dataset_type': 'MOT'}
    )


def test_tracker_accepts_the_embedding_ramp():
    Tracker(
        bbox_task_name='detections',
        algo_params={'emb_maturity_hits': 20, 'alpha_young_emb': 0.7},
    )
