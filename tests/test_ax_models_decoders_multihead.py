# Copyright Axelera AI, 2026
from pathlib import Path
from unittest.mock import MagicMock

from ax_models.decoders.multihead import DecodeYoloPoseSeg
from axelera.app.operators.context import PipelineContext


def test_configure_accepts_the_base_signature_by_keyword():
    task_graph = MagicMock()
    task_graph.get_master.return_value = 'master'
    model_info = MagicMock(manifest=None, input_width=640, input_height=480)
    op = DecodeYoloPoseSeg()
    op.configure_model_and_context_info(
        model_info=model_info,
        context=PipelineContext(),
        task_name='task',
        taskn=1,
        compiled_model_dir=Path('/compiled'),
        task_graph=task_graph,
    )
    assert op._where == 'master'
    assert op._compiled_model_dir == Path('/compiled')
    assert (op.model_width, op.model_height) == (640, 480)
