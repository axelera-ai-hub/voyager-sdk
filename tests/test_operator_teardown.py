# Copyright Axelera AI, 2026
"""An operator whose constructor fails must be destroyed without an ignored exception."""
import gc
from pathlib import Path

import pytest

from ax_models.decoders.retinaface import DecodeRetinaface
from ax_models.decoders.ssd import DecodeSsdMobilenet
from ax_models.decoders.yolact import DecodeYolact
from ax_models.decoders.yolo import DecodeYolo
from ax_models.decoders.yolo10 import DecodeYolo10
from ax_models.decoders.yolopose import DecodeYoloPose
from ax_models.decoders.yoloseg import DecodeYoloSeg
from axelera.app import utils
from axelera.app.operators.classical_cv import Tracker
from axelera.app.operators.postprocessing import (
    CTCDecoder,
    Recognition,
    SemanticSegmentation,
    TopK,
)

OPERATORS_WITH_DEL = [
    DecodeRetinaface,
    DecodeSsdMobilenet,
    DecodeYolact,
    DecodeYolo,
    DecodeYolo10,
    DecodeYoloPose,
    DecodeYoloSeg,
    Tracker,
    TopK,
    CTCDecoder,
    Recognition,
    SemanticSegmentation,
    utils.import_class_from_file(
        'DecodeSsdMobilenet',
        Path(__file__).resolve().parents[1] / 'customers' / 'qnap' / 'decoders.py',
    ),
]


@pytest.mark.filterwarnings('error::pytest.PytestUnraisableExceptionWarning')
@pytest.mark.parametrize(
    'op_class', OPERATORS_WITH_DEL, ids=lambda c: f'{c.__module__}.{c.__name__}'
)
def test_operator_rejected_by_init_is_destroyed_cleanly(op_class):
    with pytest.raises(TypeError):
        op_class(not_a_parameter_of_any_operator=1)
    gc.collect()
