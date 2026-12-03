# SafeWalk Deep Learning Deployment Readiness

**Assessment date:** 2026-12-02  
**Decision:** The existing road-damage detector is operational as a local inference prototype, but the current evidence and licensing checks are insufficient to approve a production or commercial deployment. The Pune experiments are research artifacts only. A separate opt-in experimental mask route exposes the latest checkpoint; normal analysis does not present it as a verified damage finding.

## Available models and purpose

| Model/artifact | Purpose and status | Evidence |
|---|---|---|
| `backend/models/safewalk_best.pt` | YOLO11n object detector for four RDD classes: `Longitudinal`, `Transverse`, `Alligator`, and `Pothole`. This is the only trained vision model used by an application route. | 5,512,282 bytes; 2,605,612 parameters; loads with Ultralytics 8.4.224 and completed CPU inference through both API routes. |
| `yolo11n.pt` in the parent workspace directory | Upstream initialization checkpoint named in the YOLO training arguments. It is outside this project directory and is not loaded by runtime API inference. | The model artifact records `model=yolo11n.pt`; the project-local checkpoint is self-contained for inference. |
| `deep_learning/models/infrastructure.keras` (not present) | Intended seven-label MobileNetV2 multi-label classifier: normal infrastructure, damaged/blocked footpath, flooding, broken streetlight, missing sign, and damaged road. The MobileNetV2 seven-label model remains untrained: current manifests contain only damaged-footpath mask positives, with the other six categories unknown. | `deep_learning/train.py`, `deep_learning/infer.py`; audit says not ready for the seven-class task. |
| `outputs/pune_footpath_multitask/best_multitask_footpath.pt` | Early 512-pixel MobileNetV3-Small/U-Net multitask experiment. Degenerate research baseline; not integrated. | Held-out test micro and mean-image Dice are both 0. |
| `outputs/pune_footpath_multitask_weighted/best_multitask_footpath.pt` | 256-pixel MobileNetV3-Small/U-Net with binary segmentation and low/medium/high severity heads. Trained from random initialization; research only. | Weak segmentation; severity predicts medium for every test image. |
| `outputs/pune_footpath_separate_v1/best_segmentation.pt` | Standalone MobileNetV3-Small/U-Net damage segmentation experiment, trained from scratch. Research only; not integrated. | Better than the multitask run, but test Dice remains low. |
| `outputs/pune_footpath_separate_v1/best_severity.pt` | Standalone MobileNetV3-Small three-class severity experiment, trained from scratch with balanced sampling. Research only; not integrated. | Still predicts medium for every test image. |

Implementation map: `train.py` validates manifests and trains/evaluates the intended seven-label MobileNetV2 model; `infer.py` loads that model and applies thresholding/abstention; `classify_image.py` is its compatibility wrapper. `footpath_multitask.py` defines and trains/evaluates the Pune joint model; `train_pune_separate.py` trains the standalone Pune heads. `audit_dataset.py` handles the general classifier manifest audit. `audit_indian_footpath.py`, `resolve_pune_dataset.py`, `cache_pune_samples.py`, `make_duplicate_review.py`, and `footpath_readiness.py` support Pune source review, preprocessing, duplicate handling, split creation, and readiness checks; they do not connect experimental weights to the API. `test_pipeline.py` covers classifier manifest/metric utilities, and `requirements-tensorflow.txt` records the intended TensorFlow stack. `applied_ml/condition_model.py` is a separate report-derived indicator/DBSCAN review utility; it is not an image neural network and does not predict crime or personal safety.

## Training data and rights status

### RDD2022 YOLO detector

The checkpoint metadata records a YOLO11n run using `safewalk_data.yaml`, 50 epochs, 640-pixel input, batch size 4, and CUDA device 0. The local workspace configuration points to an archive at `/mnt/c/Users/PRAVEEN/Downloads/archive`. The detector labels correspond to RDD2022's four road-defect classes. The original training split list, exact archive/export version, and a versioned copy of the training configuration are not bundled in this project directory. The repository's code MIT notice does not itself license dataset photographs; the RDD2022 source describes image licensing as CC BY-SA 4.0. Confirm that the exact local archive and annotations are covered and retain attribution/share-alike notices before distributing derived artifacts. The repository's own data audit flags local archive provenance and rights as unresolved. [RDD2022 source repository](https://github.com/sekilab/RoadDamageDetector)

The YOLO checkpoint was trained and is run through Ultralytics. Ultralytics states that YOLO code and trained models are offered under AGPL-3.0 or a commercial Enterprise license; its current guidance says proprietary/commercial API use needs the Enterprise route unless the project complies with AGPL. SafeWalk's intended distribution/licensing route is not documented here. This is a release blocker until resolved. [Ultralytics license guidance](https://www.ultralytics.com/license)

### Pune footpath experiments

The Pune v2 source has a bundled CC BY 4.0 license that permits adaptation and commercial use subject to attribution, a license link, and change notices. The project records the same license in `deep_learning/data/sources.csv`; this is a rights-screening record, not legal advice. Preserve the dataset notices and attribution with any research artifact. The bundled `LICENSE.txt` citation refers to DOI `10.5281/zenodo.15414238`, while the current v2 provenance register identifies `10.5281/zenodo.17154852`; verify that the bundled notice applies to the exact v2 archive before external release.

The prepared task-specific dataset has 565 samples after exclusions: train 390 (86 low, 175 medium, 129 high), validation 87 (21, 37, 29), and test 88 (21, 37, 30). Related groups are confined to one split. Nine exact-duplicate groups with differing masks and one unresolved high/medium label conflict were excluded. No capture/location metadata is available, so scene-level independence is not assured. The dataset has no normal-footpath negatives and sampled mask review is not a substitute for full expert re-annotation.

### Seven-label MobileNetV2 classifier

The train/validation/test manifests and source register contain no labeled image rows. The current audit correctly reports the classifier as not ready. Its default `--weights imagenet` option uses pretrained initialization; the exact weight/data rights and notices must be cleared before a future commercial training run. No such classifier checkpoint currently exists.

## Evaluation evidence

### YOLO11n

Checkpoint metadata contains aggregate RDD validation metrics only:

| Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---:|---:|---:|---:|
| 0.5556 | 0.47385 | 0.48976 | 0.24666 |

Per-class metrics and an independent labeled test evaluation are unavailable. The local RDD2022 test labels are empty, so they cannot support test accuracy claims. The local audit records CPU latency of 63.63 ms median (15 measured runs after 3 warmups), but this is a latency measurement on an unlabeled image, not an accuracy result. See [existing YOLO checkpoint review](evaluations/existing_yolo_checkpoint_review.json).

### Pune models

All figures below are held-out test results from the prepared group-aware test split. The separate run selected its epoch and segmentation threshold on validation data before test evaluation.

| Experiment | Segmentation micro Dice | Mean-image Dice | Severity accuracy | Balanced accuracy | Macro F1 | Test predictions |
|---|---:|---:|---:|---:|---:|---|
| Initial multitask baseline (512px) | 0.000 | 0.000 | 0.420 | 0.333 | 0.197 | all medium |
| Weighted multitask (256px) | 0.318 | 0.273 | 0.420 | 0.333 | 0.197 | all medium |
| Separate segmentation (256px) | 0.414 | 0.340 | — | — | — | — |
| Separate severity (256px) | — | — | 0.420 | 0.333 | 0.197 | all medium |

The separate segmentation result is an improvement over the multitask run but remains too weak to use as a product feature. Severity balanced accuracy is at chance and the confusion matrix has no correct low or high predictions. Do not integrate any of these checkpoints. Detailed metrics are in the corresponding `outputs/pune_footpath_*/evaluation.json` files.

## Current API integration

| Route | Connected implementation | Behavior |
|---|---|---|
| `POST /api/detect` | `backend.main.detect_road_damage_endpoint` → `backend.road_detection.detect_road_damage` → `backend/models/safewalk_best.pt` | Returns YOLO class IDs/names, confidence, boxes, dimensions, device, and detection count. Uses confidence threshold 0.25 and `imgsz=640`. |
| `POST /api/analyze-image` | `backend.main.analyze_image_endpoint` → the YOLO path above plus `deep_learning.infer.infer_image_bytes` | Keeps `road_damage` and `infrastructure` results separate. The absent classifier weights/mapping result in `infrastructure.status=not_trained`; YOLO remains available. |
| `POST /api/reports/{report_id}/road-image` | Combined analysis, with only YOLO's class summary attached to the report | Reports `image_stored: false`; the uploaded image is not persisted. |

Repository search and the route imports show no reference to any Pune checkpoint. The category response marks `damaged_road` available when YOLO runs and leaves other unsupported categories `not_trained`; it does not convert absent predictions into trained negative findings.

## Preprocessing, uncertainty, and user-facing behavior

- YOLO upload handling accepts JPG/PNG MIME types, caps uploads at 10 MB, decodes with OpenCV, rejects invalid images, enforces minimum dimensions, and rejects images above 25 megapixels or 12,000 pixels on an edge. Inference passes the decoded BGR image to Ultralytics, which handles model resizing/letterboxing. Output class names come from `model.names`; the checkpoint exposes the expected four labels.
- `/api/detect` and `/api/analyze-image` map input/decode errors to HTTP 400, oversized uploads to 413, and missing model/runtime errors to HTTP 503. Detection uses a fixed 0.25 confidence threshold; it does not expose a `low_confidence`/unknown state for road detections.
- The MobileNetV2 inference code has no trained seven-label checkpoint. It resizes RGB input to model dimensions, uses a 0.5 configurable threshold, returns multiple labels, and abstains with `low_confidence` if none cross threshold. It says scores are uncalibrated and excludes contradictory normal-plus-defect output.
- API and report UI copy describes model outputs as visible-condition review aids and says they do not assess personal safety, crime, or harassment. The UI handles an unavailable or low-confidence classifier separately.
- One unsafe implication remains: an empty YOLO detection list is rendered as **“no damage detected”** and stored as `no_damage_detected`. At a fixed threshold, this means only that no box passed the threshold; it does not establish absence of road damage. Change this wording to “no detections above the model threshold” or “not assessed,” and retain a clear false-negative caveat before broad user exposure.

## Runtime and verification

Current environment: CPython 3.12.10, PyTorch 2.15.0+cpu, TorchVision 0.29.2+cpu, Ultralytics 8.4.224, OpenCV 4.11.0.86. NVIDIA GeForce RTX 4050 Laptop GPU is physically present, but PyTorch is CPU-only and reports CUDA unavailable. The TensorFlow-native classifier runtime remains blocked by Windows Application Control; no security policy was changed. YOLO inference works on CPU.

Earlier runtime checks and current focused verification:

- Real FastAPI smoke request to `/api/detect`: HTTP 200; one `Transverse` detection at confidence 0.5443 on the local 512 x 512 smoke image.
- Real FastAPI smoke request to `/api/analyze-image`: HTTP 200; same YOLO result, classifier `not_trained`, and the expected safety limitation.
- Current `python -m unittest discover -s tests -p test_detection_api.py -v`: 9 passed after the response wording and status assertion were updated. Focused coverage includes legacy summary compatibility, streetlight `not_trained` status, and the opt-in experimental mask route.
- The full seven-label dataset audit was run after merging the pole-grouped UMBRELLA rows. It reports no missing/corrupt images or exact duplicates and remains not training-ready for five categories.
- Model-size/latency benchmarks use CPU forward timing; no TensorFlow security control was bypassed.

The route tests use mocked model outputs; the separate smoke requests above exercised the actual YOLO checkpoint. Smoke output confirms loading and inference, not accuracy.

## Deployment status and next work

### Ready for limited technical use

- Existing YOLO checkpoint loads, maps the four expected classes, and executes CPU inference through both image endpoints.
- Upload validation, separation of road/infrastructure outputs, report-image non-persistence, and HTTP errors are implemented.
- API and UI explicitly limit the interpretation to visible conditions and state that the models do not evaluate crime or overall personal safety.
- Pune preprocessing, group-aware splits, evaluation records, and research checkpoints are preserved separately.

### Experimental; do not deploy

- All Pune segmentation/severity models remain research-only. The newest Small/Large models have validation-only results; earlier test results are historical and the test split is exposed. The latest checkpoints are available only through the explicitly experimental mask route.
- The seven-label MobileNetV2 design and inference path: manifests now exist, but five classes have no positive labels, the footpath class has no verified negatives, and the only streetlight source is an insufficient UK operational-fault proxy. No seven-label checkpoint exists.
- The YOLO checkpoint's accuracy on current SafeWalk/Bengaluru phone imagery: domain-specific test performance has not been established.

### Incomplete before production or commercial release

1. Resolve Ultralytics AGPL-3.0 versus Enterprise requirements for the intended service and retain the chosen license evidence.
2. Pin the RDD archive version, image/annotation attribution and share-alike notices, original training manifests, and `safewalk_data.yaml` with the model's provenance record. Confirm the pretrained YOLO11n initialization terms as well.
3. Create a genuinely independent, labeled road-damage evaluation set with route/scene grouping; report per-class precision/recall, mAP, false negatives, and threshold behavior. Do not use the unlabeled RDD test partition as evidence.
4. Retain the zero-detection caveat in user-facing copy. The existing report image-label token is preserved for database compatibility but must not be interpreted as confirmed absence.
5. If pursuing the seven-label model, first obtain rights-cleared, reviewed, class-appropriate data and clear the ImageNet initialization and runtime. Keep unknown labels unknown; do not reuse Pune severity results as proof of readiness.
6. Verify release packaging: `.gitignore` excludes `*.pt`, so confirm the operational YOLO checkpoint is deliberately included in deployment artifacts and protected from replacement.
7. Keep the Deep Learning guide, dataset rights register, and deployment addendum synchronized as source acquisition and evaluations change.

**Overall recommendation:** retain YOLO for controlled demonstration/review until data/model licensing and independent evaluation are complete. Keep Pune masks opt-in and visibly experimental; never treat them as a confirmed defect or severity rating. No image model in this project predicts crime or overall personal safety.


## Addendum: current model and API state (2026-12-02)

The original seven-label classifier remains untrained because the current manifests contain Pune footpath positives and a UK streetlight operational-fault proxy, while five classes lack positives and other unknown values remain masked. A separate validation-only comparison now exists at `outputs/pune_footpath_mnv3_improvement_20261202/` (Small and Large MobileNetV3 U-Net encoders, random initialization, 8 epochs, no test split loaded). Validation mean-image Dice was 0.358 (Small) and 0.361 (Large); micro-Dice was 0.460 and 0.461 respectively. These are exploratory validation figures and do not satisfy deployment evaluation.

The API has an opt-in `/api/experimental/footpath-segmentation` route that returns a visibly experimental mask from these checkpoints. `/api/detect` remains the existing YOLO route. `/api/analyze-image` returns `footpath_damage` status metadata once (not a contradictory overwritten object) and preserves the established road, infrastructure and summary keys. Zero road detections are described as no detections above threshold, not proof of no damage.

The UMBRELLA example is a separate CC BY 4.0 source, not a Bangalore-equivalent dataset: it is UK pole-mounted upward-facing camera imagery with ON/OFF operational labels. Its verified 2,412 source frames yield 56 high-confidence fault positives across only four poles. Do not describe those labels as verified physical breakage or use them for India performance claims. The source is too small in independent positive pole groups to train a useful model, so none was trained or integrated.
