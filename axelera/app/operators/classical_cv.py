# Copyright Axelera AI, 2025
# classical cv operators
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Union

from axelera import types

from .. import gst_builder, logging_utils
from .base import BaseClassicalCV, builtin_classical_cv
from .context import PipelineContext

LOG = logging_utils.getLogger(__name__)


# The type the C++ tracker reads each OC-SORT parameter as. It ignores a value of another
# type, so a YAML `1` given for a bool would silently leave the option off.
_OCSORT_PARAM_TYPES = {
    'det_thresh': float,
    'max_age': int,
    'min_hits': int,
    'iou_threshold': float,
    'delta': int,
    'inertia': float,
    'w_assoc_emb': float,
    'alpha_fixed_emb': float,
    'emb_maturity_hits': int,
    'alpha_young_emb': float,
    'max_id': int,
    'aw_enabled': bool,
    'aw_param': float,
    'cmc_enabled': bool,
    'enable_id_recovery': bool,
    'rec_image_rect_margin': int,
    'rec_track_min_time_since_update_at_boundary': int,
    'rec_track_min_time_since_update_inside': int,
    'rec_track_min_age': int,
    'rec_track_merge_lap_thresh': float,
    'rec_track_memory_capacity': int,
    'rec_track_memory_max_age': int,
    'rec_track_min_hits': int,
    'rec_merge_keep_most_hits_id': bool,
    'class_aware': bool,
    'class_groups': str,
}
# An int is accepted for a float. type() rather than isinstance(), since a bool is an int.
_ACCEPTED_TYPES = {bool: (bool,), int: (int,), float: (int, float), str: (str,)}
_TYPE_NAMES = {bool: 'a bool', int: 'an int', float: 'a float', str: 'a string'}


@builtin_classical_cv
class Tracker(BaseClassicalCV):
    '''Configure tracker.'''

    bbox_task_name: str  # a meta which contains bounding boxes
    embeddings_task_name: str | None = None  # a meta which contains embeddings
    # Attach each track's averaged re-ID embedding (TrackedObject.appearance_embedding).
    # Off by default: it costs host time on every frame (oc-sort with embeddings only).
    report_embedding: bool = False
    algorithm: str = 'oc-sort'
    algo_params: Dict[str, Union[int, float, bool, str]] = None
    # history_length is now maintained by gst; TODO: support this in Python
    history_length: int = 30
    filter_callbacks: Dict[str, Dict] = None
    determine_object_attribute_callbacks: Dict[str, Dict] = None
    min_width: int = 0
    min_height: int = 0
    label_filter: List[str] = []

    def _post_init(self):
        supported_algorithms = [
            'sort',
            'scalarmot',
            'oc-sort',
            'bytetrack',
            'tracktrack',
        ]
        self.algorithm = self.algorithm.lower()
        assert (
            self.algorithm in supported_algorithms
        ), f'Only {supported_algorithms} are supported for now'
        assert (
            isinstance(self.algo_params, dict) or self.algo_params is None
        ), f'algo_params must be a dict or None, got {type(self.algo_params)}'
        assert (
            not self.report_embedding or self.embeddings_task_name
        ), 'report_embedding needs embeddings_task_name: the embedding comes from re-ID'
        assert (
            not self.report_embedding or self.algorithm == 'oc-sort'
        ), f'report_embedding needs algorithm oc-sort, got {self.algorithm}'
        self._verify_params()
        self._algo_params_json: Optional[Path] = None

        def _adapt_callback_dict(
            name: str, callback_dict: dict[str, dict[str, Any]] | None
        ) -> None:
            # Adapts the callback dictionary in-place to ensure all values are strings.
            if callback_dict is None:
                return
            assert isinstance(
                callback_dict, dict
            ), f'{name} must be a dict|None, got {type(callback_dict)}'
            res = {}
            for task_name, options in callback_dict.items():
                assert 'lib' in options, f'lib must be provided for {name}'
                res[task_name] = {k: str(v) for k, v in options.items()}
            callback_dict.update(res)

        _adapt_callback_dict('filter_callbacks', self.filter_callbacks)
        _adapt_callback_dict(
            'determine_object_attribute_callbacks', self.determine_object_attribute_callbacks
        )

        self._submodels_with_boxes_from_tracker = set(k for k in self.filter_callbacks or {})

    def configure_model_and_context_info(
        self,
        model_info: types.ModelInfo,
        context: PipelineContext,
        task_name: str,
        taskn: int,
        compiled_model_dir: Path | None,
        task_graph,
    ):
        super().configure_model_and_context_info(
            model_info, context, task_name, taskn, compiled_model_dir, task_graph
        )
        context.submodels_with_boxes_from_tracker = self._submodels_with_boxes_from_tracker

    def _verify_params(self):
        if self.algo_params is None:
            return

        if self.algorithm == 'oc-sort':
            supported_params = list(_OCSORT_PARAM_TYPES)
        elif self.algorithm == 'bytetrack':
            supported_params = [
                'frame_rate',
                'track_buffer',
            ]
        elif self.algorithm == 'sort':
            supported_params = [
                'det_thresh',
                'maxAge',
                'minHits',
                'iouThreshold',
            ]
        elif self.algorithm == 'scalarmot':
            supported_params = [
                'maxLostFrames',
            ]
        elif self.algorithm == 'tracktrack':
            supported_params = [
                'det_thr',
                'init_thr',
                'match_thr',
                'tai_thr',
                'penalty_p',
                'penalty_q',
                'reduce_step',
                'max_time_lost',
                'min_len',
                'min_box_area',
                'alpha',
                'use_cmc',
                'dataset_type',
            ]

        for k in self.algo_params:
            if k not in supported_params:
                raise ValueError(f'Only {supported_params} are supported for {self.algorithm}')

        # An empty class_groups is the default, which the C++ tracker accepts on its own.
        if self.algorithm == 'oc-sort' and self.algo_params.get('class_groups', '') != '':
            if not self.algo_params.get('class_aware'):
                raise ValueError(
                    'class_groups needs class_aware: true; without it every class links to '
                    'every other.'
                )
            # YAML reads a lone id (class_groups: 7) as a number; the tracker takes text and
            # would reject a number. Any other type is left to the type check below.
            if type(self.algo_params['class_groups']) is int:
                self.algo_params['class_groups'] = str(self.algo_params['class_groups'])

        if self.algorithm == 'oc-sort':
            # Checked here because the C++ tracker is built on the first frame, where its
            # own type error would abort the pipeline.
            for k, v in self.algo_params.items():
                expected = _OCSORT_PARAM_TYPES[k]
                if type(v) not in _ACCEPTED_TYPES[expected]:
                    raise ValueError(
                        f"oc-sort parameter '{k}' must be {_TYPE_NAMES[expected]}, got {v!r}"
                    )
        else:
            # Text is meant for dataset_type only. Any other text, such as track_buffer: 30x, the
            # C++ tracker would silently replace with its default.
            for k, v in self.algo_params.items():
                if isinstance(v, str) and k != 'dataset_type':
                    raise ValueError(
                        f"{self.algorithm} parameter '{k}' must be a number or a bool, got {v!r}"
                    )

        if self.algorithm == 'oc-sort' and self.algo_params.get('enable_id_recovery'):
            max_age = self.algo_params.get('max_age')
            boundary = self.algo_params.get('rec_track_min_time_since_update_at_boundary')
            inside = self.algo_params.get('rec_track_min_time_since_update_inside')
            if max_age is not None:
                if boundary is not None:
                    if max_age < boundary:
                        raise ValueError(
                            'max_age must be >= rec_track_min_time_since_update_at_boundary when '
                            'enable_id_recovery is true; this is necessary for the ID recovery feature '
                            '(memory bank) to work correctly; boundary reappearing trackers may never '
                            'be added when max_age is smaller.'
                        )
                if inside is not None:
                    if max_age < inside:
                        raise ValueError(
                            'max_age must be >= rec_track_min_time_since_update_inside when '
                            'enable_id_recovery is true; this is necessary for the ID recovery feature '
                            '(memory bank) to work correctly; inside reappearing trackers may never '
                            'be added when max_age is smaller.'
                        )

    def __del__(self):
        # _post_init may have raised before setting it
        algo_params_json = getattr(self, '_algo_params_json', None)
        if algo_params_json is not None and algo_params_json.exists():
            algo_params_json.unlink()

    def build_gst(self, gst: gst_builder.Builder, stream_idx: str):
        if self._algo_params_json is None:
            with tempfile.NamedTemporaryFile(suffix='.json', mode='w', delete=False) as t:
                t.write(json.dumps(self.algo_params))
            self._algo_params_json = Path(t.name)

        embeddings_meta_key = (
            str()
            if self.embeddings_task_name is None
            else f'embeddings_meta_key:{self.embeddings_task_name};'
        )

        def _fill_callbacks_option(callbacks: Dict[str, Dict[str, Any]], name: str) -> str:
            if not callbacks:
                return str()
            option = f'{name}:'
            for key, value in callbacks.items():
                option += f'key={key}'
                for k, v in value.items():
                    option += f'&{k}={v}'
                option += '?'
            option = option[:-1]
            option += ';'
            return option

        filter_callbacks_option = _fill_callbacks_option(self.filter_callbacks, 'filter_callbacks')
        determine_object_attribute_callbacks_option = _fill_callbacks_option(
            self.determine_object_attribute_callbacks, 'determine_object_attribute_callbacks'
        )

        input_to_tracker_meta = self.bbox_task_name

        if (self.min_width > 0) or (self.min_height > 0):
            input_to_tracker_meta = f'{self.bbox_task_name}_adapted_as_input_for_{self.task_name}'
            gst.axinplace(
                lib='libinplace_filterdetections.so',
                options=f'input_meta_key:{self.bbox_task_name};'
                f'output_meta_key:{input_to_tracker_meta};'
                f'hide_output_meta:1;'
                f'min_width:{self.min_width};'
                f'min_height:{self.min_height}',
            )

        mode = ''
        if (
            self.algo_params
            and 'cmc_enabled' in self.algo_params
            and self.algo_params['cmc_enabled']
        ):
            mode = 'read'

        gst.axinplace(
            lib='libinplace_tracker.so',
            mode=mode,
            options=f'tracker_meta_key:{self.task_name};'
            f'input_meta_key:{input_to_tracker_meta};'
            f'output_meta_key:boxes_created_by_tracker_task_{self.task_name};'
            f'{embeddings_meta_key}'
            f'{"report_embedding:1;" if self.report_embedding else ""}'
            f'history_length:{self.history_length};'
            f'algorithm:{self.algorithm.lower()};'
            f'algo_params_json:{self._algo_params_json};'
            f'{filter_callbacks_option}'
            f'{determine_object_attribute_callbacks_option}',
        )

    def exec_torch(self, image, predict, axmeta):
        raise NotImplementedError("Tracker is not yet implemented for torch pipeline")
