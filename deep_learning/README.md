# Infrastructure condition classifier

This adds a separate **multi-label** image classifier beside the existing YOLO11n road-damage detector. It reuses MobileNetV2 transfer learning but changes the output layer to seven independent sigmoid scores with binary cross-entropy. A photo may show more than one condition. The model describes visible infrastructure only; it cannot infer whether a place or person is safe.

## Classes and data status

The requested labels are `normal_infrastructure`, `damaged_footpath`, `blocked_footpath`, `flooding`, `broken_streetlight`, `missing_sign`, and `damaged_road`. **No seven-label infrastructure classifier has been trained.** The 583-image Pune source is acquired under its artifact-level CC BY 4.0 license; after duplicate/conflict review, 565 curated samples are represented in the manifests. Footpath segmentation experiments exist, but are research-only and do not provide a validated SafeWalk classifier. The RDD2022 test labels are empty and cannot be treated as verified negatives. Current rights and audit status are in `deep_learning/DATASETS.md` and `deep_learning/data/DATASET_AUDIT.md`.

Do not begin training merely because files exist. First check dataset rights, label quality, capture-group splits, near duplicates, class balance, and whether each proposed category has enough diverse examples. The preflight floor of ten positive examples per class per split is only a structural guard, not evidence of statistical sufficiency.

## Python 3.12 environment and package pins

The project uses Python 3.12.10. Before repair, the global environment had NumPy 1.26.4, TensorFlow 2.21.0, and `ml-dtypes` 0.7.0; `ml-dtypes` required NumPy 2, causing the C-API import error. TensorFlow 2.18.1 supports the pinned NumPy 1.26 stack. The TensorFlow-related packages were pinned to:

| Package | Version |
|---|---:|
| Python | 3.12.10 |
| NumPy | 1.26.4 |
| TensorFlow | 2.18.1 |
| ml-dtypes | 0.4.1 |
| Keras | 3.8.0 |
| TensorBoard | 2.18.0 |
| OpenCV | 4.11.0.86 (unchanged) |
| PyTorch | 2.15.0 (unchanged) |
| Ultralytics | 8.4.224 (unchanged) |

Pins are listed in `requirements-tensorflow.txt`. The package versions and dependency constraints are now compatible, and `pip check` reports no broken requirements. **TensorFlow import could not be verified in this Windows session:** Windows Application Control blocks TensorFlow's native `_pywrap_tensorflow_internal` DLL even after retrying outside the sandbox. No security policy was changed. If your machine enforces the same restriction, use an approved Python environment/IT allowlisting or WSL with a supported TensorFlow install; then run the verification below before training.

In PowerShell, from the project root:

```powershell
python --version
python -c "import numpy as np, tensorflow as tf, ml_dtypes; print('numpy', np.__version__); print('tensorflow', tf.__version__); print('ml_dtypes', ml_dtypes.__version__)"
```

Expected versions are Python 3.12, NumPy 1.26.4, TensorFlow 2.18.1, and ml-dtypes 0.4.1. Do not train unless this import command succeeds. Existing YOLO dependencies were left at their prior versions; verify them with `python -c "import torch, ultralytics, cv2; print(torch.__version__, ultralytics.__version__, cv2.__version__)"`.

## Dataset manifest format

Put three CSV manifests and the associated images under `deep_learning/data/`:

```text
deep_learning/data/
  train.csv
  validation.csv
  test.csv
  images/...
```

Each split CSV has `image_path`, `group_id`, `source_id`, `label_policy_version`, `review_status`, and all seven class columns. Image paths are relative to `deep_learning/data`. Labels are `0`, `1`, or unknown (`?`, `unknown`, or blank); unknown targets are masked out of training loss and per-class evaluation, never converted to negatives. More than one condition can be positive in a row. A reviewed normal image has only `normal_infrastructure=1`. `group_id` identifies a photo burst, video, survey walk, source scene, or other near-duplicate group; never split one group across train/validation/test. Exact duplicates are rejected by the trainer. The dataset auditor checks file presence/decode, provenance, labels, split groups and class distribution. Human review remains required for labels and near-duplicate alerts.

Each split manifest also requires `source_id`, `label_policy_version`, and `review_status=approved`. Register each source in `sources.csv` with the basic provenance fields plus separate `image_license_id` and `annotation_license_id`, commercial permissions for use/modification/training/deployment/weight redistribution, obligations, evidence URL, and legal-review status. All manifest source IDs must be registered. The auditor blocks readiness when rights are unresolved or legal review remains required. The source register is copied into the training metadata.

See `DATASETS.md` for the schema example, candidate sources, licensing, class mapping decisions, and collection checklist. Do not create artificial or copied images to fill missing categories. Do not use unlabeled/empty annotations as normal examples.

## Train and evaluate

Only after the dataset is genuinely labeled, reviewed, licensed, and split:

```powershell
python -m deep_learning.train --data-dir deep_learning/data --epochs 15 --fine-tune-epochs 5
```

This command requests ImageNet initialization by default. Do not run it for a commercial-target model unless that specific checkpoint and its training-data lineage are cleared for commercial deployment and weight distribution. The currently available Pune experiments used random initialization and TorchVision architectures only; no pretrained weights were downloaded. This note does not change the existing academic pipeline or its behavior. Training-only augmentation is embedded in the model. The validation split selects checkpoints; the held-out test split is evaluated after model fitting. A default minimum of 10 positive labels per class per split is required as a weak preflight floor. Increase it if appropriate; it does not prove adequacy.

The run saves `deep_learning/models/infrastructure.keras`, `infrastructure.classes.json`, `infrastructure.training.json`, training/validation curves, per-class binary confusion matrices, and a test precision/recall/F1 report under `infrastructure_evaluation/`. Existing artifacts are preserved unless `--overwrite` is explicitly passed. Reported metrics apply only to the supplied, reviewed test split.

Before training, run `python -m deep_learning.audit_dataset --initialize-empty-manifests`. It writes `DATASET_AUDIT.md` and `.json` in the data directory; initialized empty manifests intentionally fail readiness. The trainer's default floor of 10 known positive labels per class per split is only a structural guard, not evidence of statistical adequacy.

## Inference and API integration

Standalone classifier inference:

```powershell
python -m deep_learning.infer "C:\path\to\real-image.jpg" --model deep_learning/models/infrastructure.keras --threshold 0.5
```

The classifier emits every category above the threshold. If none passes, it returns `low_confidence` and top candidates without asserting a class. Scores are uncalibrated outputs, not proof of condition or risk.

The existing `POST /api/detect` endpoint is unchanged and returns YOLO detections. `POST /api/analyze-image` returns independent `road_damage` and `infrastructure` result objects plus a readable summary. Until a labeled classifier model exists, the latter explicitly reports `not_trained`; the YOLO result remains available. The optional report-image workflow uses the same combined analysis and persists only YOLO's label summary, not the photo. It never combines either output into a personal-safety score.

Start the backend from the project root with `python -m uvicorn backend.main:app --reload`. Example combined API request:

```powershell
curl.exe -F "file=@C:\path\to\road-photo.jpg" http://127.0.0.1:8000/api/analyze-image
```

Run tests from the project root with `python -m unittest discover -s deep_learning` and `python -m unittest discover -s tests`. See the top-level `README.md` and `PROJECT_COMPLETION_AUDIT.md` for broader app and deployment instructions.


## Current acquisition and experiment status (2026-12-02)

The Pune v2 archive and annotations are preserved under `data/raw/indian_footpath_damage/`. Curated split manifests contain 565 reviewed image/mask pairs (390 train, 87 validation, 88 test); all other SafeWalk labels remain unknown. The seven-label audit correctly fails because six categories have no verified positives.

Research-only segmentation experiments are recorded in `outputs/pune_footpath_mnv3_improvement_20261202/`. The validation-only 8-epoch random-initialized runs did not load the test split: MobileNetV3-Small achieved validation micro-Dice 0.460 and mean-image Dice 0.358; MobileNetV3-Large achieved 0.461 and 0.361. These are validation results, not an independent performance claim. Earlier experiments did evaluate the historical test split; it is now considered exposed and must not be used for model selection. No Pune result is an approved production model.

The Bristol UMBRELLA example archive is acquired and its verified high-confidence operational-fault labels are present in the standard manifests under pole-grouped splits. Only 56 positives across four poles were found, so no model was trained; the data are a UK operational-fault proxy, not confirmed hardware damage or Bangalore performance. IDD/MTSVD remain gated on current official terms.
