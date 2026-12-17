#!/usr/bin/env python
# Copyright Axelera AI, 2026
"""Quantization-aware training (QAT) for the axgraph backend, then compile.

torchao's PT2E QAT calls run with AxeleraQuantizer(is_qat=True); the model is fine-tuned to
match the float model's outputs (no labels needed); finalize then fits the chip's lookup tables.
"""
import argparse
import copy
from pathlib import Path

from PIL import Image
import torch
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
import torchvision

from axelera.graph_compiler.api import compile_single_graph
from axelera.graph_compiler.config import CompilerConfig
from axelera.graph_compiler.quantize import AxeleraQuantizer, AxeleraQuantizerConfig, finalize
from axelera.graph_compiler.types import DType, Pipeline, TensorType


def quantize_aware_train(model, calls, steps, lr, device):
    """prepare_qat_pt2e, fine-tune against the float model, convert_pt2e, finalize."""
    config = AxeleraQuantizerConfig()
    graph = torch.export.export(model, calls[0], strict=False).module()
    # is_qat=True: without it prepare_qat_pt2e inserts no fake-quantizers and trains in float.
    prepared = prepare_qat_pt2e(graph, AxeleraQuantizer(config, is_qat=True))
    # Batch norm stays in eval mode: its statistics drift at small batches. The fake-quantizers
    # still round in the forward pass and pass gradients through.
    move_exported_model_to_eval(prepared)
    prepared.to(device)
    with torch.no_grad():  # calibrate first, so training starts from ranges seen on real data
        for (x,) in calls:
            prepared(x.to(device))
    teacher = copy.deepcopy(model).to(device).eval()
    optimizer = torch.optim.Adam([p for p in prepared.parameters() if p.requires_grad], lr=lr)
    for step in range(steps):
        x = calls[step % len(calls)][0].to(device)
        with torch.no_grad():
            target = teacher(x)
        loss = torch.nn.functional.mse_loss(prepared(x), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    prepared.to('cpu')  # convert and finalize run on the CPU
    return finalize(convert_pt2e(prepared), calls, config=config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, help='directory of training/calibration images')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=Path('build/resnet18-qat'))
    args = parser.parse_args()

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights).eval()
    preprocess = weights.transforms()
    paths = sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
    )
    # One call per image, at batch 1: the batch the model is exported and compiled with.
    calls = [(preprocess(Image.open(p).convert('RGB')).unsqueeze(0),) for p in paths]

    quantized = quantize_aware_train(model, calls, args.steps, args.lr, args.device)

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
