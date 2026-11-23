# Deep Learning: infrastructure image classification

This module is a MobileNetV2 transfer-learning pipeline for **real labeled images**. It never downloads, fabricates or relabels training images. Folder names define the classes, so the available labels determine whether examples such as `pothole`, `damaged_footpath`, `flooding`, `broken_streetlight`, `missing_sign` and `normal_infrastructure` can be trained. Classification is image-level, not object detection.

## Current data and runtime status

`deep_learning/data/`, `deep_learning/models/`, and `deep_learning/training/` contain no image data or saved model. The repository scan found no labeled images in `datasets/` either; the road GeoJSON is geospatial line data, not image labels. Consequently, there is no valid train/validation/test run or model result to report.

The venv contains TensorFlow 2.18.1 as a `cp311-cp311-win_amd64` wheel. The configured Python 3.11 launcher returns Windows `Access is denied`; the working Python is 3.14, where TensorFlow is not installed and importing the venv package fails (`ModuleNotFoundError: distutils`). TensorFlow 2.18's tested Windows matrix lists Python 3.9–3.12. Repair a supported Python environment before training. The code imports TensorFlow lazily, so help, data-layout validation and metric tests can run on Python 3.14.

## Required labeled folder layout

Create one class-named directory under each split and place the **same real, reviewed labels** in each split:

```text
deep_learning/data/
  train/
    pothole/                 # real labeled images
    normal_infrastructure/
  validation/
    pothole/
    normal_infrastructure/
  test/
    pothole/
    normal_infrastructure/
```

Use a separate held-out test split and avoid near-duplicate or adjacent video frames crossing splits. The trainer requires at least one supported image per class per split, but that is only a structural check, not enough data for a scientifically reliable result. Keep the dataset's source, license, labeling policy, and split manifest with the images.

## Train and evaluate

From the project root, after repairing/activating a Python 3.9–3.12 environment with TensorFlow 2.18.1 and OpenCV installed:

```powershell
python -m deep_learning.train --data-dir deep_learning/data --epochs 15 --fine-tune-epochs 5
```

The default uses ImageNet MobileNetV2 weights, training-only horizontal flip/rotation/zoom/contrast augmentation, a frozen-backbone stage, optional final-layer fine tuning, and fixed random seed 42. The first run may need network access to obtain the standard ImageNet weights; `--weights none` skips pretrained weights and is **not** transfer learning.

The run writes `deep_learning/models/infrastructure.keras`, `infrastructure.classes.json`, and `infrastructure.training.json`, plus a per-class JSON/text classification report and labeled confusion-matrix CSV in `deep_learning/models/infrastructure_evaluation/`. It refuses to overwrite existing artifacts unless `--overwrite` is explicitly given. Test metrics are computed only after training using the held-out `test/` split.

## Inference

```powershell
python -m deep_learning.infer "C:\path\to\real-image.jpg" --model deep_learning/models/infrastructure.keras
```

The command loads the saved class mapping and returns the top class and softmax scores. These scores are not calibrated confidence and do not imply model accuracy. It fails clearly if the image, model, class mapping or TensorFlow runtime is unavailable. The existing `classify_image()` function delegates to this same inference path.

## Current verification boundary

Run `py -3.14 -m deep_learning.train --help`, `py -3.14 -m deep_learning.infer --help`, and the pure metric/layout tests while TensorFlow is unavailable. A real training, validation, test, confusion-matrix result and prediction cannot be produced until both blockers are resolved: provide a licensed labeled image dataset and a working supported TensorFlow runtime. No placeholder weights or fabricated accuracy are included.
