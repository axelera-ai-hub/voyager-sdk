# Copyright Axelera AI, 2026
"""Convert an ONNX graph below opset 12 to opset 12.

WHAT IT LOOKS LIKE WITHOUT THE PASS
    The axgraph build stops while it imports the ONNX file, before anything is
    quantized. The error names a node the importer cannot convert, for example
    `loc("MaxPool_6"): error: failed to legalize operation 'torch.operator'
    that was explicitly marked illegal: ... {name = "onnx.MaxPool"}`. The
    graph compiler's ONNX importer converts `MaxPool` only from opset 12, so an
    opset-11 `MaxPool` is left as an operator it cannot lower.

WHAT THE PASS DOES
    Runs `onnx.version_converter` to opset 12 when the graph's default domain
    is older. The converter rewrites each node to the newer definition of the
    same operator. A graph that is already at opset 12 or later is not changed.

WHICH MODELS NEED IT
    ONNX files exported at opset 11 or older. In the Axelera Model Zoo that is
    `resnet10t_imagenet`. Read your file's `opset_import` to check:
    `[o.version for o in onnx.load(path).opset_import if o.domain in ('', 'ai.onnx')]`.

WHY IT CAN BE TRUSTED
    `run` compares the original and the converted graph on a seeded random
    input with the `outputs_equivalent` check the other ONNX rewrites here
    use, at a 1e-5 tolerance, and raises when they disagree. The check needs
    onnxruntime to run both graphs. When onnxruntime is missing, or cannot run
    a graph (a custom-domain operator, a graph with several inputs), it logs
    a warning and the converted graph is used unchecked.
"""

from __future__ import annotations

import onnx
from onnx import version_converter

from ._onnx import outputs_equivalent

# What happens if you do not run this pass. Free text, not a category: a build
# that stops is the easy case, and the ones that quietly cost you something are
# the reason this line exists. The README table repeats it verbatim, and a test
# keeps the two equal.
WITHOUT_IT = 'the build stops: the ONNX importer cannot convert an opset-11 MaxPool'

# Compiler backends this rewrite is valid for. axrelay imports opset 11 as it is.
SUPPORTS = ('axgraph',)

# Weight formats it operates on. A build in another format skips it.
SOURCE_KINDS = ('.onnx',)

# One line, printed by `apply` when the pass runs.
DESCRIPTION = 'ONNX graph below opset 12 converted to opset 12'

# What retires this pass. Every pass here is a workaround with an end date.
RETIREMENT_CONDITION = (
    'the graph compiler ONNX importer converts opset-11 MaxPool, '
    'or the zoo weight is re-exported at opset 12 or later'
)

# Set to the SDK version that absorbed the fix to start the one-release grace
# period: the pass is skipped with a warning instead of running.
DEPRECATED_IN = None

TARGET_OPSET = 12

# The converter rewrites each node to the same arithmetic, so the outputs match
# to float rounding. This is tighter than the 1e-4 of the sibling rewrites,
# which change the arithmetic.
EQUIVALENCE_TOLERANCE = 1e-5


def _default_opset(model: onnx.ModelProto) -> int | None:
    """Version of the default ONNX domain ('' and 'ai.onnx' name it), or None if not imported."""
    for entry in model.opset_import:
        if entry.domain in ('', 'ai.onnx'):
            return entry.version
    return None


def run(model: onnx.ModelProto) -> onnx.ModelProto | None:
    """Convert `model` to opset 12, or return `None` when it is already there."""
    opset = _default_opset(model)
    if opset is None or opset >= TARGET_OPSET:
        return None
    converted = version_converter.convert_version(model, TARGET_OPSET)
    if not outputs_equivalent(
        model, converted, rtol=EQUIVALENCE_TOLERANCE, atol=EQUIVALENCE_TOLERANCE
    ):
        raise RuntimeError(
            f'upgrade_onnx_opset: the opset-{TARGET_OPSET} graph does not compute what the '
            f'opset-{opset} graph computes. Re-export the model at opset {TARGET_OPSET} or '
            'later, then drop the pass from PRE_COMPILE_PASSES.'
        )
    return converted
