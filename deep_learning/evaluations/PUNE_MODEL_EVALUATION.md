# SafeWalk model evaluation summary

Assessment date: 2026-12-02. No model in this report predicts overall personal safety.

## Existing road detector

The original `backend/models/safewalk_best.pt` YOLO11n model remains unchanged and continues to power `/api/detect` and the road-damage component of `/api/analyze-image`. Its checkpoint review, provenance limits and measured CPU inference latency are in [`existing_yolo_checkpoint_review.json`](existing_yolo_checkpoint_review.json). It has four RDD box classes. There is no independent labeled Bangalore test result; aggregate metrics in the checkpoint are training-run validation metrics, not new evaluation results.

## Pune footpath models

Pune v2 curated data: 390 train / 87 validation / 88 historical test images. Severity distribution is train low/medium/high = 86/175/129, validation = 21/37/29, test = 21/37/30. All images have a non-empty damage mask; there are no verified clean-footpath negatives. The historical test split has already been used by prior experiments and is not an untouched benchmark. The newest comparison intentionally did not load it.

| Checkpoint | Test or validation evidence | Model bytes | CPU forward median / p90 |
|---|---|---:|---:|
| Early multitask MobileNetV3-Small U-Net + severity | Historical test micro-Dice 0.000, mean-image Dice 0.000; severity macro-F1 0.197 | 9,174,791 | 47.8 / 57.6 ms |
| Weighted multitask MobileNetV3-Small U-Net + severity | Historical test pixel precision 0.218, recall 0.592, micro-Dice 0.318, mean-image Dice 0.273; severity macro-F1 0.197 | 9,174,983 | 47.5 / 50.5 ms |
| Separate MobileNetV3-Small U-Net segmentation | Historical test pixel precision 0.354, recall 0.498, micro-Dice 0.414, mean-image Dice 0.340 | 8,874,235 | 48.6 / 51.1 ms |
| Separate MobileNetV3-Small severity classifier | Historical test accuracy 0.420, balanced accuracy 0.333, macro-F1 0.197; predicted `medium` for all 88 samples | 4,136,947 | 10.3 / 11.1 ms |
| New MobileNetV3-Small U-Net, random initialization | Validation pixel precision 0.374, recall 0.597, micro-Dice 0.460, mean-image Dice 0.358; test was not loaded | 8,872,441 | 47.3 / 55.6 ms |
| New MobileNetV3-Large U-Net, random initialization | Validation pixel precision 0.409, recall 0.527, micro-Dice 0.461, mean-image Dice 0.361; test was not loaded | 20,755,133 | 61.2 / 63.4 ms |

CPU latency is model-forward only on one fixed validation-manifest image, with four warmups and 20 timed calls; preprocessing, checkpoint load, and output encoding are excluded. Full end-to-end inference timing for the two new models is in [`pune_footpath_inference_benchmark.json`](pune_footpath_inference_benchmark.json): MobileNetV3-Large median 79.6 ms / p90 82.8 ms; MobileNetV3-Small median 71.1 ms / p90 73.5 ms. These are timing measurements, not accuracy claims.

Severity models are not useful: all-medium predictions yield zero recall for low and high severity. Segmentation models have substantial false positives and false negatives, no clean negatives for false-alert testing, uncertain mask semantics, and weak same-city sample diversity. Keep the checkpoints experimental; the opt-in API route labels its mask as unverified.

Per-run metrics, thresholds, class confusion matrices, training settings, losses and limitations are in each experiment's `evaluation.json` or `validation_evaluation.json`; epoch-level loss histories are in each adjacent `training_history.json`. The test split is exposed and must not be used for further model selection.

## UMBRELLA streetlight source

The example archive has 2,412 readable images and source annotations. After the confidence >=0.90 filter, the source proxy has 56 fault positives and 1,930 operational negatives, but positives occur on only four of 17 poles. Pole-group holdout yields 12/20/24 positives across train/validation/test. Each validation/test positive set is from one pole, and the imagery is UK pole-mounted upward-facing capture. This is insufficient to train and evaluate a SafeWalk streetlight model. No streetlight model was trained; the labels are an operational-fault proxy, not confirmed broken hardware.

## Seven-class classifier status

The original MobileNetV2 seven-output sigmoid classifier and masked-label loss remain unchanged and untrained. The audit has 2,551 manifest images (train 1,625, validation 475, test 451), preserving `?` for unknown labels. It finds 0 missing files, 0 corrupt files and 0 exact duplicate rows; all 169 cross-split perceptual-hash candidates were reviewed as distinct captures. The audit fails only because there are no positive samples in `normal_infrastructure`, `blocked_footpath`, `flooding`, `missing_sign` and classifier `damaged_road`. `damaged_footpath` has positives but no verified negatives; UMBRELLA has a proxy label and insufficient positive pole diversity. Do not train the seven-class classifier or claim those categories are supported.
