---
title: "Pipeline"
---

# Pipeline

> [!WARNING]
> **Deprecated:** the YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and
> `InferenceStream`). Build new applications with the
> [Pipeline Builder](../pipeline-builder/README.md), starting from a Model Zoo recipe.
> [Moving from YAML pipelines](../pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

How the Voyager SDK inference pipeline is structured, from raw video frame to structured results. This section covers the YAML-based GStreamer pipeline. For the Pythonic alternative, see [Pipeline Builder](../pipeline-builder/README.md).

| Page | What it covers |
|------|---------------|
| [Pipeline Basics](pipeline-basics.md) | How a pipeline is defined in YAML: tasks, operators, the GStreamer runtime, and how data flows from input to output. |
| [Model Formats](model-formats.md) | The three file types in a compiled model: ONNX (input), `.axmodel` (compiled binary), and `model.json` (pipeline descriptor). |
| [GStreamer Operators](gst-operators.md) | Reference for all built-in operators: resize, normalize, decode (YOLO, SSD, classification), NMS, tracker, and utilities. |
| [YAML Pipeline Operators](yaml-operators.md) | Reference for the pre- and post-processing operators of the `pipeline:` section of a network YAML file. |
| [Inference Configuration](inference-configuration.md) | The `handle_*` YAML flags that decide which data transformations the framework performs and which your decoder performs. |
