---
title: "Cascaded Pipelines"
---
# Cascaded Pipelines

> [!WARNING]
> **Deprecated:** the YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and
> `InferenceStream`). Build new applications with the
> [Pipeline Builder](../reference/pipeline-builder/README.md), starting from a Model Zoo recipe.
> [Moving from YAML pipelines](../reference/pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

How to chain two models together so the output of the first feeds the input of the second.

A typical use case: a detector finds objects of interest, then a classifier runs on each detected region to make a finer prediction.

This page covers YAML pipelines. To build the same cascade from Python operators, see the [Cascade Tutorial](pipeline-builder/cascade-tutorial.md).

---

## How it works

In a cascade pipeline, the second model's `input` section specifies `source: roi` — meaning it receives region-of-interest crops from a previous model's detections, not the full frame:

```yaml
pipeline:
  - first-model:
      postprocess:
        - decoder:
            label_filter: bottle     # only pass 'bottle' detections downstream

  - second-model:
      input:
        type: image
        source: roi                  # crop from detections, not the full frame
        where: first-model           # which upstream task to take ROIs from
        label_filter: bottle         # filter by class
        which: CENTER                # selection strategy: CENTER, AREA, or SCORE
        top_k: 10                    # max number of ROIs to process per frame
```

The `which` field controls which crops get passed when there are many detections:
- `CENTER` — crop closest to the frame center
- `AREA` — largest crop by bounding-box area
- `SCORE` — highest-confidence detection

---

## Example: detect bottles → classify wine type

The SDK ships a ready-to-run cascade: SSD-MobileNetV1 detects objects (filtering for `bottle`), then ResNet50 classifies each detected bottle into subcategories (red wine, white wine, beer).

```bash
./inference.py ssd-mobilenetv1-resnet50 usb:0
```

> [!NOTE]
> The first run will compile both models for your hardware, which takes longer than single-model pipelines. This is a one-time process — subsequent runs use the cached compiled models.


The YAML definition for this pipeline is at `ax_models/reference/cascade/with_tracker/ssd-mobilenetv1-resnet50.yaml`. Its `pipeline` section is:

```yaml
pipeline:
  - detections:
      model_name: SSD-MobileNetV1-COCO
      template_path: $AXELERA_FRAMEWORK/pipeline-template/ssd-tensorflow.yaml
      postprocess:
        - decode-ssd-mobilenet:
            conf_threshold: 0.4
            label_filter: bottle
  - tracking:
      model_name: tracker
      input:
        source: full
        color_format: RGB
      cv_process:
        - tracker:
            algorithm: oc-sort
            bbox_task_name: detections
  - classifications:
      model_name: ResNet50-ImageNet1K
      input:
        type: image
        source: roi
        where: tracking
        label_filter: bottle
        which: CENTER
        top_k: 10
      preprocess:
        - resize:
            width: 224
            height: 224
        - torch-totensor:
        - normalize:
            mean: 0.485, 0.456, 0.406
            std: 0.229, 0.224, 0.225
      postprocess:
        - topk:
            k: 1
```

The `tracking` task adds persistent object IDs across frames before the classifier runs, and the classifier takes its ROIs from it (`where: tracking`). This is useful if you want to know which tracked object has which wine classification over time.

---

## Building your own cascade

1. **Start with two Model Zoo models** that cover your detection and classification tasks.
2. **Copy the cascade YAML pattern** — set `label_filter` in the detector's postprocessing to the class you want to classify.
3. **Set `where:` in the second model's input** to the name of the first pipeline task.
4. **Choose `which:`** based on your use case (`CENTER` is a good default).
5. **Deploy both models together:**

```bash
./deploy.py customers/mymodels/my-cascade.yaml
```

---

## Adding a tracker

Any object detection stage can include a tracker before the ROI crops are passed downstream:

```yaml
postprocess:
  - decode-ssd-mobilenet:
      label_filter: car
  - tracker:
      algorithm: oc-sort    # sort, scalarmot, oc-sort, bytetrack, tracktrack
```

See [GStreamer Operators — inplace_tracker](../reference/pipeline/gst-operators.md#inplace_tracker) for tracking algorithm options.

---

## See also

- [Deploy Custom Weights](custom-weights.md) — use your own models in a cascade
- [GStreamer Operators](../reference/pipeline/gst-operators.md) — the operators used in pipeline YAML
- [Run Inference in Python](run-inference-in-python.md) — access per-task metadata from cascades in Python
