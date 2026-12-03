# Pune Footpath Experiment Implementation Report

Date: 2026-12-02

## Outcome

MobileNetV3-Large is the current **experimental candidate**, as requested. MobileNetV3-Small remains the baseline. This is a validation-only model selection decision, not a deployment recommendation. Neither model has been evaluated on the held-out test split in these experiments, and neither should be presented as verified damage detection.

## Experiments and actual validation results

Both runs used the prepared group-aware train and validation splits: 390 training samples and 87 validation samples. Training used 256×256 inputs, batch size 2, eight epochs, AdamW (learning rate 2e-4, weight decay 2e-4), and a 0.5 × BCEWithLogits (positive weight 5) + 0.5 × soft Dice objective. Encoders were randomly initialized. Augmentation used synchronized horizontal flips and small rotations, plus mild brightness/contrast changes. The test manifest was not loaded, and neither test images nor test metrics were used. Checkpoints and histories are in the separate experiment directory below; previous experiments were retained.

| Role | Architecture | Best epoch | Validation threshold | Mean-image Dice | Micro Dice | Micro IoU | Pixel precision | Pixel recall | Training time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | MobileNetV3-Small encoder + custom U-Net decoder | 6 | 0.775 | 0.3581 | 0.4596 | 0.2983 | 0.3736 | 0.5969 | 777.95 s |
| Experimental candidate | MobileNetV3-Large encoder + custom U-Net decoder | 5 | 0.725 | 0.3613 | 0.4606 | 0.2992 | 0.4093 | 0.5265 | 1578.96 s |

The Large model's selected validation mean-image Dice is 0.0032 higher; its micro Dice is 0.0010 higher. This small difference does not establish meaningful superiority. Its lower recall also means more annotated positive pixels were missed at the selected threshold. Thresholds and best epochs were chosen from validation data only.

## Training and validation history

Per-epoch train loss, train Dice at 0.5, validation loss, validation Dice at 0.5, validation mean-image Dice, and validation-selected threshold are recorded in each `training_history.json`.

- Small: train loss decreased from 0.8142 to 0.6590. Validation loss reached its minimum, 0.6945, at epoch 6, and rose to 0.7390 by epoch 8. Validation Dice and threshold-selected metrics varied substantially across epochs.
- Large: train loss decreased from 0.8051 to 0.6544. Validation loss reached its minimum, 0.6736, at epoch 5, and rose to 0.6881 by epoch 8. Threshold-selected validation mean-image Dice peaked at epoch 5 (0.3613) and was 0.3604 at epoch 8.

The falling train losses with noisier, non-monotonic validation behavior indicate generalization instability and some train/validation gap. Eight epochs on this small, weakly adjudicated dataset are insufficient to distinguish conclusively between underfitting and overfitting. These results do not establish a reliable damage boundary.

## Checkpoint and inference verification

Both saved checkpoints were loaded from disk and run on three samples drawn only from the validation split. Each produced `(3, 1, 256, 256)` probabilities matching the validation mask dimensions, with finite values in `[0, 1]`.

- Small checkpoint: `deep_learning/outputs/pune_footpath_mnv3_improvement_20261202/mobilenet_v3_small/best_model.pt` (best epoch 6).
- Selected Large checkpoint: `deep_learning/outputs/pune_footpath_mnv3_improvement_20261202/mobilenet_v3_large/best_model.pt` (best epoch 5).

An API smoke request using a validation image returned a correctly sized mask through `POST /api/experimental/footpath-segmentation`, with `status=experimental`, variant `mobilenet_v3_large`, and a warning that outputs are unverified. This endpoint is opt-in and is not connected to the normal damage flow or frontend.

## API and model status checks

- `POST /api/detect`: HTTP 200 on a validation-image smoke request. It loaded and used the existing SafeWalk YOLO11n checkpoint, returning one detection on that single request. This confirms runtime operation only, not accuracy. The checkpoint was not changed.
- `POST /api/analyze-image`: HTTP 200 on the same smoke request; its road-damage result identified SafeWalk YOLO11n. Existing response keys remain, with additive status fields.
- `GET /api/infrastructure/model-status`: HTTP 200; streetlight status is `not_trained`.
- `/api/analyze-image` also reported `streetlight_damage.status=not_trained`. Streetlight data rights remain unresolved; no streetlight detector was trained.

The existing exploratory, multitask, Small, Large, and RDD2022 files were preserved. The newly created Small and Large checkpoints are separate artifacts; no old checkpoint was overwritten or removed. No new model has been integrated into the default road-detection route.

## Hardware

Training ran on CPU using Python 3.12.10, PyTorch 2.15.0+cpu, and TorchVision 0.29.2+cpu. The machine has an NVIDIA RTX 4050 Laptop GPU (6 GB class), but this PyTorch build reports CUDA unavailable, so the GPU was not used. These timings are CPU timings. No packages or environment settings were changed as part of the training work.

## Tests and checks

- `python -m unittest discover -s tests -p test_detection_api.py`: **9 tests passed** in 91.184 seconds. Existing Kafka deprecation and socket resource warnings appeared; no test failed.
- `python -m unittest discover -s tests -p test_infrastructure_inference.py`: **3 tests passed**.
- `py_compile` for the new model/training/inference modules and `backend/main.py`: passed.
- Validation-only checkpoint and mask-probability checks: passed for both architectures.
- Endpoint smoke checks: experimental footpath segmentation, `/api/detect`, `/api/analyze-image`, and model status all returned HTTP 200 with expected status fields.

## Limitations and remaining work

- No held-out test evaluation was performed. Do not compare these validation results with prior test scores as if they were the same evaluation.
- The 565-sample prepared dataset is small; the split has 390 train and 87 validation samples. Masks have not completed independent reviewer adjudication, and the dataset lacks verified clean-path whole-image negatives and useful scene metadata.
- Both runs used randomly initialized encoders. No pretrained weights were used.
- Segmentation metrics remain modest and threshold-dependent, particularly with a validation pixel recall of 0.5265 for the selected Large checkpoint. False positives and missed damage remain plausible.
- The API smoke image and single road-model response are operational checks, not an accuracy evaluation.
- Streetlight physical-damage detection remains untrained and rights-blocked. A powered-off lamp cannot be inferred as physical damage from this work.
- There is no basis here for deployment, infrastructure condition certification, crime prediction, harassment prediction, or an overall personal-safety score.

## Recommendation

Keep MobileNetV3-Large as an isolated experimental candidate and MobileNetV3-Small as its baseline. Do not deploy either. Prioritize human adjudication of training/validation masks and collection of representative clean-path negatives; then improve the training/runtime setup and run a pre-registered model selection process. Evaluate once on the held-out test split only after the complete model, threshold, and hyperparameters are frozen.

