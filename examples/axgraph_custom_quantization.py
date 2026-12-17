#!/usr/bin/env python
# Copyright Axelera AI, 2026
"""Quantize a PyTorch model with your own algorithm for the axgraph backend, then compile it.

The standard torchao calls run with AxeleraQuantizer; the custom algorithm here is a bias
correction after convert_pt2e; finalize then fits the chip's lookup tables.
"""
import argparse
import copy
import functools
from pathlib import Path

from PIL import Image
import torch
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
import torchvision

from axelera.graph_compiler.api import compile_single_graph
from axelera.graph_compiler.config import CompilerConfig
from axelera.graph_compiler.quantize import AxeleraQuantizer, AxeleraQuantizerConfig, finalize
from axelera.graph_compiler.types import DType, Pipeline, TensorType

LAYERS = {torch.ops.aten.conv2d.default, torch.ops.aten.linear.default}


def channel_means(graph, calls, names):
    """Mean output of each named node per channel, over the calibration calls."""
    sums = {}

    class Record(torch.fx.Interpreter):
        def run_node(self, node):
            out = super().run_node(node)
            if node.name in names:
                channel = 1 if node.target == torch.ops.aten.conv2d.default else out.dim() - 1
                dims = [d for d in range(out.dim()) if d != channel]
                sums[node.name] = sums.get(node.name, 0) + out.mean(dim=dims)
            return out

    with torch.no_grad():
        for call in calls:
            Record(graph).run(*call)
    return {name: total / len(calls) for name, total in sums.items()}


def bias_correction(converted, reference, calls):
    """Remove each conv/linear layer's mean quantization error through its bias."""
    layers = [
        n
        for n in converted.graph.nodes
        if n.target in LAYERS and len(n.args) > 2 and getattr(n.args[2], 'op', None) == 'get_attr'
    ]
    floating = channel_means(reference, calls, {n.name for n in layers})
    for node in layers:  # in graph order, re-measuring after each correction
        quantized = channel_means(converted, calls, {node.name})[node.name]
        *path, leaf = node.args[2].target.split('.')
        owner = functools.reduce(getattr, path, converted)
        bias = getattr(owner, leaf)
        new = (bias - (quantized - floating[node.name])).detach()
        if isinstance(bias, torch.nn.Parameter):
            new = torch.nn.Parameter(new, requires_grad=False)
        setattr(owner, leaf, new)  # a new tensor: the graph shares parameters with the model
    return converted


def quantize(model, calls):
    """The standard torchao PT2E calls with AxeleraQuantizer, the custom step, then finalize."""
    config = AxeleraQuantizerConfig()
    graph = torch.export.export(model, calls[0], strict=False).module()
    prepared = prepare_pt2e(graph, AxeleraQuantizer(config))
    with torch.no_grad():
        for call in calls:
            prepared(*call)
    reference = copy.deepcopy(prepared)  # the calibrated float graph
    converted = bias_correction(convert_pt2e(prepared), reference, calls)
    return finalize(converted, calls, config=config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'images', type=Path, help='directory of calibration images (100 or more is typical)'
    )
    parser.add_argument('--output', type=Path, default=Path('build/resnet18-custom-quant'))
    args = parser.parse_args()

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights).eval()
    preprocess = weights.transforms()
    paths = sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
    )
    # One call per image, at batch 1: the batch the model is exported and compiled with.
    calls = [(preprocess(Image.open(p).convert('RGB')).unsqueeze(0),) for p in paths]

    quantized = quantize(model, calls)

    # The settings ResNet-18 needs: see "Compile" in docs/user-guides/axgraph-quantization.md.
    config = CompilerConfig(
        output_dir=args.output,
        pipeline=Pipeline.GENERIC,
        emit_execution_plan=True,
        resources=0.25,
    )
    input_types = (TensorType(shape=(1, 3, 224, 224), dtype=DType.FLOAT32),)
    print(f'[axm] {compile_single_graph(quantized, config, input_types)}')


if __name__ == '__main__':
    main()
