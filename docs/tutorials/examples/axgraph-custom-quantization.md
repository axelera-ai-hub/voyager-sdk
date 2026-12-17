---
title: "Your own quantization algorithm on axgraph"
---
# Your own quantization algorithm on axgraph

[`examples/axgraph_custom_quantization.py`](../../../examples/axgraph_custom_quantization.py)
quantizes torchvision's ResNet-18 with the standard torchao PT2E calls and
`AxeleraQuantizer`, adds a custom algorithm (a bias correction after
`convert_pt2e`), finishes the model with `finalize`, and compiles it to an `.axm`.

Use it as the starting point when you want your own quantization algorithm
instead of the one-call helper `quantize_pt2e`, which runs only Axelera's steps.

## What you'll learn

- Where your own code can run: before `prepare_pt2e`, in calibration, and after `convert_pt2e`
- How to read a layer's output from the calibrated float graph and from the converted graph
- Why the converted graph's tensors must be replaced, not edited in place
- How `finalize` and `compile_single_graph` follow your algorithm

## Prerequisites

- Voyager SDK installed and activated, with `torchao`
- A directory of calibration images (100 or more is typical)

## Run it

```bash
python examples/axgraph_custom_quantization.py /path/to/calibration/images
```

The script prints `[axm] <path>` with the compiled model.

## How it works

`quantize()` is the standard path: export, `prepare_pt2e` with `AxeleraQuantizer`,
the calibration forwards, `convert_pt2e`. Before converting, it keeps a copy of the
calibrated graph, which still computes in float, as the reference.
`bias_correction()` then visits each convolution and linear layer in graph order,
compares the mean output per channel of the converted graph with the reference,
and moves the layer's bias by the difference. Re-measuring after each layer
matters: correcting every layer from one measurement over-corrects.

`finalize` runs after your algorithm, so the lookup tables it fits see the
values your algorithm produced.

Bias correction is an example, not a recommendation: whether it helps depends on
the model. The rules for what an algorithm may change are in
[Quantizing for the axgraph backend](../../user-guides/axgraph-quantization.md#use-your-own-quantization-algorithm).
