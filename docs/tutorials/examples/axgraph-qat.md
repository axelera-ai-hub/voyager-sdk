---
title: "Quantization-aware training on axgraph"
---
# Quantization-aware training on axgraph

[`examples/axgraph_qat.py`](../../../examples/axgraph_qat.py) fine-tunes
torchvision's ResNet-18 with torchao's PT2E quantization-aware training (QAT)
calls and `AxeleraQuantizer`, finishes the model with `finalize`, and compiles it
to an `.axm`.

Use it when post-training quantization loses too much accuracy and you can
afford a short fine-tune.

## What you'll learn

- How to prepare a model for QAT with `prepare_qat_pt2e` and `AxeleraQuantizer(config, is_qat=True)`
- Why the prepared model is calibrated before training
- How to fine-tune against the float model's outputs, with no labels
- How `convert_pt2e`, `finalize` and `compile_single_graph` follow training

## Prerequisites

- Voyager SDK installed and activated, with `torchao`
- A directory of training images, which also serve as calibration images

## Run it

```bash
python examples/axgraph_qat.py /path/to/images --steps 200 --lr 1e-5
```

Training runs on the GPU when one is present (`--device cpu` to override);
`convert_pt2e` and `finalize` run on the CPU.

The script prints `[axm] <path>` with the compiled model.

## How it works

`prepare_qat_pt2e` inserts fake-quantizers that round in the forward pass and
let gradients through. `is_qat=True` is required: without it the quantizer
inserts no fake-quantizers, and training never sees the rounding. The prepared model is
moved to eval mode so batch norm keeps its statistics, then calibrated on the
images so every fake-quantizer starts from a range seen on real data.

Each step runs one image through the prepared model and the float model, and
minimizes the mean squared error between their outputs. Replace that loss with
your task loss and labels if you have them. After training, `convert_pt2e`
produces the int8 graph and `finalize` fits the lookup tables on it.

The rules for what QAT needs are in
[Quantizing for the axgraph backend](../../user-guides/axgraph-quantization.md#quantization-aware-training).
