# Copyright Axelera AI, 2026
"""Tail kernels a recipe names to run something other than the model's own tail.

`op.load` runs a model's postamble graph (the host-side ONNX tail) unless a
`Postamble(kernel=...)` names a kernel to run in its place. The kernels here are
for a recipe's declared approximate variants: they compute less than the graph
does, on purpose, so a variant that names one states its fidelity and what it
costs. A standard pipeline never names one.

A kernel is named by import path (`Postamble(kernel='shared.tails:IdentityPostamble')`),
because `op.load` refuses a class it cannot import by name, and this directory
travels with every recipe.

shortcut: the name resolves only while this directory's parent is on sys.path (the
recipe's own run, or `axzoo` inside `shared_importable()`), and a package saved from such
a pipeline cannot name it; give the kernel an installed home when a variant ships packaged.
"""

from __future__ import annotations

from axelera.runtime import op


class IdentityPostamble(op.Operator):
    """Hand on what the postamble graph reads, and do not run the graph.

    The graph's inputs are the model's outputs, unpadded and dequantized to float, in
    the shape the graph declares for them. A tail that ends in a resize and a reduction
    (an upsample, then an argmax) then runs the reduction after this, at the size the
    model produced, instead of after the resize: argmax before upsample.
    """

    # The plain slot, which hands over unpadded float tensors; the fused slot would hand
    # over the raw padded int8 output, which this kernel would pass on unchanged.
    postamble_slot = 'kernel'

    def __init__(self, infos, _model_width: int, _model_height: int):
        if len(infos) != 1:
            raise ValueError(
                f'IdentityPostamble hands on one tensor, and this model has {len(infos)} '
                'outputs; write a kernel that returns the value the pipeline after it expects'
            )
        super().__init__()

    def __call__(self, tensor):
        return tensor
