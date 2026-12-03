# Pune Footpath Model Improvement Assessment

**Date:** 2026-12-02  
**Scope:** Read-only review of prepared Pune data, stored checkpoints/evaluations, training scripts, and validation-only segmentation diagnostics. No training was run; no checkpoint, split, dataset, application code, or API was changed. The held-out test set was not re-inferred or used for model selection or threshold tuning; historical aggregate metrics are quoted from its existing saved evaluations.

## Recommendation

Keep the task as **binary semantic segmentation** and develop a segmentation-only model. For the first controlled comparison, use a U-Net decoder with a MobileNetV3-Large encoder, plus the current MobileNetV3-Small U-Net as a replication baseline. Use a ResNet-18 U-Net/FPN as the alternative-encoder comparison. Start around 384 px, profile at batch 2 on the RTX 4050, and move to 512 px or overlapping tiles only if memory permits.

Use a pretrained encoder only after the exact checkpoint's provenance and commercial-use terms are cleared. Current experiments used random initialization. Do not make a deployment claim: the annotation meaning is inconsistent in the reviewed sample, the data is small and lacks clean-path negatives, and the 0.414 test micro Dice is exploratory. The saved severity branch is also unusable and should be excluded from the next segmentation experiment.

## 1. Prepared dataset audit

The prepared v2 set contains 565 usable image/mask/severity rows after excluding 18 rows from nine exact-duplicate groups with differing annotations. Existing prepared manifests contain 390 training, 87 validation, and 88 test rows. All related duplicate-group members are assigned to one split; this is group-aware, but the data has no route/location/capture-burst identifiers, so independent street-scene coverage cannot be confirmed. The source set contains no known clean/undamaged footpath negatives.

Training severity counts are low 86, medium 175, high 129; validation 21/37/29; test 21/37/30. Severity is not used as a target in the recommended segmentation-only run.

### Alignment and encoding

The audit records 583/583 image-mask pairs dimension-matched after EXIF orientation correction, and zero empty masks. There are 432 two-frame MPO source images; only frame 0 has the provided mask and severity row, so frame 0 is used. The frame review shows that frame 1 is not identical content and must not be treated as another labeled observation. The 47 mask files encoded as JPEG are decoded by content signature despite their `.png` suffix. Masks are predominantly black/white; JPEG introduces near-edge gray values, but the audit found no pixels in the ambiguous 32–223 band. Foreground fraction was effectively stable for thresholds 32 through 224 (about 15.19%). Threshold 128 is therefore technically reasonable.

Image and mask transforms use EXIF transpose, the same aspect-preserving letterbox geometry, bicubic RGB resize, nearest-neighbor mask resize, and background padding. These choices preserve binary labels and geometric correspondence in preprocessing. No obvious systematic image-mask displacement is visible in the supplied `prepared/mask_alignment_review.jpg` samples.

### Annotation quality from visual review

The existing review sheet compares original images and threshold-128 overlays. In the visible examples, masks sometimes follow a narrow crack, sometimes cover a whole tile/slab or a broad path patch, and sometimes mark a small section around a surface boundary. Examples such as `Train/1001.jpg` (thin crack), `Train/1028.jpg` (rectangular slab), `Train/4008.jpg` (large tile area), and `Test/1071.jpg` (broad foreground patch) appear geometrically aligned, but they do not demonstrate one consistent rule for whether the target means a crack, a damaged paving unit, a whole visibly rough area, or an affected footpath region. Some marked regions are difficult to distinguish from ordinary joints, texture, or surface transitions at the review-sheet scale.

This is a **sample-level concern, not a claim that the full annotation set is wrong**. The audit explicitly says the masks have not been independently re-annotated by a civil/pavement domain reviewer. Nine exact duplicate photo pairs have different masks; the associated rows were excluded, not reconciled. The high/medium severity conflict for `4008.jpg`/`1092.jpg` remains unresolved and both are excluded. JPEG mask edges are technically binarizable, but visual semantics still need a documented rubric and independent adjudication.

**Finding:** preprocessing/alignment is not the leading demonstrated failure. The mask file format and target threshold are sound enough for experiments; the boundary definition and annotator consistency are not yet established well enough for a reliable damage-area product.

## 2. Existing runs and root-cause analysis

### Stored segmentation results

| Experiment | Model / run | Selection | Test result (historical; not revisited here) |
|---|---|---|---|
| `pune_footpath_multitask_weighted` | Random-init TorchVision MobileNetV3-Small encoder + custom U-Net decoder and severity head; 256 px; 2,253,764 parameters; CPU; 12 epochs, batch 8 | Validation-selected threshold 0.35; joint validation score combines segmentation mean-image Dice and severity macro-F1 | Micro Dice **0.3182**, mean-image Dice **0.2729**, precision **0.2176**, recall **0.5923**, IoU **0.1892**. Severity accuracy **0.4205**, balanced accuracy **0.3333**, macro F1 **0.1973**; all 88 test predictions were medium. |
| `pune_footpath_separate_v1` | Random-init MobileNetV3-Small + U-Net segmentation-only; separate random-init MobileNetV3-Small severity classifier; 256 px; CPU; 15 segmentation epochs | Segmentation checkpoint and probability threshold selected on validation mean-image Dice; saved threshold 0.725 | Micro Dice **0.413754**, mean-image Dice **0.339971**, precision **0.353639**, recall **0.498494**, IoU **0.260839**. Severity again predicted medium for all 88 test images. |

The separate segmentation run is the best recorded model, but precision and recall are both low. Its recorded test counts are TP 283,552, FP 518,261, FN 285,265. Thus it labels many non-target pixels as damaged and misses a similar number of target pixels. Raising/lowering one threshold cannot resolve both types of error at once.

### Curves and whether this is underfit or overfit

The separate run's saved history has only **training loss** and validation Dice/threshold, not validation loss or training Dice. Training loss declines from 0.8432 at epoch 1 to 0.6782 at epoch 15. Validation mean-image Dice generally climbs from 0.2092 to 0.4018, with its best value at the final recorded epoch; validation micro Dice at that epoch is 0.4840. There is no recorded late-epoch validation collapse. These curves do **not** support a confident diagnosis of classic overfitting. Since the metric was still improving at the 15-epoch limit, insufficient optimization/training time is plausible, but the missing train/validation loss pair prevents a direct fit-gap diagnosis.

At the already-recorded validation-selected threshold, historical validation mean-image Dice (0.402) exceeds the historical test mean-image Dice (0.340) by about 0.062; validation micro Dice (0.484) exceeds historical test micro Dice (0.414) by about 0.070. This suggests generalization weakness, split variation, annotation variation, or some combination. It is not sufficient to attribute the gap solely to overfitting. The validation set is small, and the held-out test set has already been evaluated by prior experiments; it is not a pristine benchmark. Do not use it again for selection or threshold tuning.

### Validation-only prediction review

The output folder contains the saved checkpoint, aggregate `evaluation.json`, and `training_history.json`; it does not contain per-image prediction masks, FP/FN overlays, or image-level error reports. To inspect failure modes without using the test set, the saved epoch-15 checkpoint was run read-only on the **87 validation rows only**, at its saved threshold 0.725. A small diagnostic sheet was written under the system temporary directory, not into the experiment folder. Five fixed examples spanning low through high validation Dice were reviewed; they are illustrative, not a new benchmark:

| Prepared validation row (original source folder is shown in path) | Validation Dice | FP pixels | FN pixels | Visible issue in this sample |
|---|---:|---:|---:|---|
| `Train/3062.jpg` | 0.000 | 0 | 255 | Small annotated region was entirely missed. The broad scene also makes the intended footpath boundary unclear at 256 px. |
| `Train/7008.jpg` | 0.266 | 12 | 12,304 | Prediction covers only a small part of a substantially larger annotated path region. |
| `Train/1095.jpg` | 0.426 | 2,675 | 4,023 | Predicted irregular regions do not match the simple labeled slab area; both spill and missed target pixels. |
| `Val/1111.jpg` | 0.574 | 6,914 | 982 | Prediction expands beyond the narrow target stripe into a broader paving region. |
| `Train/6049.jpg` | 0.915 | 961 | 2,415 | The broad damaged patch is mostly localized, though the predicted boundary remains offset. |

These observations support both under-detection and over-segmentation. Because even the ground-truth sample boundaries vary in scale and definition, not every mismatch can be assigned confidently to the network. Crucially, no test predictions were regenerated or inspected for this assessment.

### Main contributing factors

1. **Small effective training set:** 390 training images are few for learning varied street texture and camera geometry from random initialization.
2. **Low spatial resolution:** resizing source imagery to 256x256 can remove fine cracks, narrow gaps, and tile-edge detail. Thin defects may become subpixel or visually indistinguishable after downsampling.
3. **No pretrained initialization:** the encoder must learn generic image features from the small Pune set. Weight licensing was the reason prior runs avoided pretrained files; any new weight artifact needs a separate provenance/license check.
4. **No clean negatives:** all samples are damaged examples, so false-positive rejection on intact paths is not evaluated or trained as a deployment behavior.
5. **Ambiguous mask semantics:** the sample overlays suggest varied target granularity; duplicate masks conflict. The model may be learning inconsistent visual cues.
6. **Small, same-collection validation and test:** limited split sizes make checkpoint and threshold selection noisy. Missing scene metadata means correlated capture scenes may remain across partitions despite duplicate grouping.
7. **Short run / incomplete monitoring:** validation Dice was still improving at epoch 15. No validation loss or training Dice was logged, so diagnosing convergence and generalization is incomplete.
8. **Task balancing in multitask run:** joint optimization with a severity head whose predictions collapsed may interfere with segmentation checkpoint selection. The separate experiment is better evidence that segmentation should be trained/evaluated alone.

Pixel imbalance exists (about 15.2% foreground across the audited source masks), but the separate run already used BCE `pos_weight=5` plus soft Dice. Its remaining low precision and recall indicate that class weighting alone is not the remedy.

## 3. Architecture comparison

| Candidate | Fit for these masks | RTX 4050 / Windows practicality | Main caveats | Assessment |
|---|---|---|---|---|
| **Current U-Net + MobileNetV3-Small** | Semantic mask output matches the label type; skip connections preserve some spatial detail. | Lightest candidate and already implemented. Can support a clean reproducibility baseline. | Previous model was random-init, 256 px, and yielded 0.414 micro Dice. Small encoder and reduced resolution are weak for fine defects. | Keep as baseline, not as the proposed final model. |
| **U-Net + MobileNetV3-Large** | Same semantic-mask formulation with stronger encoder capacity and multi-scale skips. | Practical first upgrade on 6 GB VRAM at 384 px, batch 1–2 with AMP and gradient accumulation; profile before choosing 512. | Larger than Small; ImageNet/COCO pretrained weights require artifact-specific license/provenance review. | **Recommended first candidate.** Keep decoder/data pipeline stable to isolate encoder and resolution changes. |
| **U-Net/FPN + ResNet-18** | Semantic output, well understood multi-scale features; useful independent encoder comparison. | Usually manageable at 384 px with small batches; 512 px may need batch 1/AMP. | More parameters/activation memory than the current compact encoder; pretraining weights need rights review. | Strong second architecture comparison if the first candidate is viable. |
| **DeepLabV3 with MobileNetV3-Large** | Good contextual multi-scale segmentation; TorchVision publishes a MobileNetV3-Large version. | A lightweight semantic architecture option; official TorchVision documentation lists about 11M parameters for the COCO/VOC weights. | Output stride/context design may blur narrow boundaries; pretrained COCO/VOC weight license/provenance must be cleared and the weights do not supply a footpath model. | Optional comparison after U-Net; not my first pick for crack-like masks. |
| **YOLO segmentation** | Current dataset labels are semantic masks for damaged areas, not clear separate object instances. Converting masks to polygons/instances can split thin lines or connected damage in arbitrary ways. | Nano/small variants are practical on the GPU; tooling is mature. | Instance segmentation is a mismatch unless each defect is defined as an instance. Ultralytics code/models are AGPL-3.0 by default; private/commercial deployment may require a separate license or compliant project release. | Do not start here. Consider only if the product changes to discrete defect instances and labels are re-annotated accordingly. |
| **LR-ASPP MobileNetV3 / other lightweight semantic heads** | Semantic label output; memory-friendly baseline for low-compute inference. | Very light for 6 GB GPU and potentially edge inference. | Less decoder detail than U-Net/FPN may not suit small crack boundaries; initial use still depends on a legal pretrained checkpoint or scratch training. | Optional lower-bound model, not preferred over U-Net for these masks. |

The official TorchVision model reference documents `deeplabv3_mobilenet_v3_large` and its weight metadata; segmentation_models.pytorch documents U-Net/FPN decoder and encoder options. These are implementation references, not evidence that any pretrained weights are licensed for this product. Ultralytics' own licensing page describes AGPL-3.0 and its separate Enterprise path for proprietary/commercial use. [TorchVision DeepLabV3-MobileNetV3](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html), [SMP encoders](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/docs/encoders.rst), [Ultralytics segmentation task](https://docs.ultralytics.com/tasks/segment), [Ultralytics license](https://www.ultralytics.com/license).

## 4. GPU and Windows environment

Read-only environment check:

| Component | Observed |
|---|---|
| Python | 3.12.10, Windows x64 |
| PyTorch / TorchVision | 2.15.0+cpu / 0.29.2+cpu |
| `torch.version.cuda` / CUDA availability / cuDNN | None / false / none |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB reported |
| Driver | NVIDIA 610.91; `nvidia-smi` reports CUDA UMD 13.3 |
| System RAM | Machine described by user as 16 GB; previous run reported about 5.7 GB available at start (availability varies with other applications). |

The GPU is recognized by the driver but **cannot currently be used by PyTorch** because the installed build is CPU-only. The driver version appears sufficient for CUDA 12.x/13.x runtime compatibility at the NVIDIA driver level (NVIDIA documents 580+ as the CUDA 13.x minor-compatibility baseline), but compatibility must still be matched to the exact PyTorch binary, Python version, and GPU. [NVIDIA CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

PyTorch provides official Windows instructions and recommends selecting a CUDA compute platform from its installer selector, then checking `torch.cuda.is_available()`. No packages, drivers, Python settings, or security controls were changed in this review. Do not bypass Windows Application Control. Only after normal administrator/IT approval, create a separate project virtual environment and install the official compatible PyTorch/TorchVision binary there; verify `torch.version.cuda`, `torch.cuda.is_available()`, device name, and a small allocation before training. Do not replace the current environment in place. [PyTorch Windows installation and verification](https://pytorch.org/get-started/locally/).

For the 6 GB RTX 4050 and 16 GB system RAM, begin at **384x384, batch 2**, mixed precision after a finite-loss check, `num_workers=0` on Windows, and gradient accumulation to reach effective batch 4–8. If memory is stable, compare batch 1–2 at 512 px. If full-image resizing still removes small defects, use overlapping 512 px crops/tiles and stitch logits back to the source frame; every crop from one source image must stay in its existing split. 512 px and tile feasibility must be measured, not assumed. Keep caches modest and leave RAM headroom for Windows.

## 5. Proposed training and selection strategy

### Data/annotation gate

1. Preserve all source files and existing manifests. Do not modify the test CSV or regenerate any split.
2. Create an annotation-review queue from the existing **train and validation rows only**. Have two reviewers apply a written rule for the target: mark visible damaged paving material only, with an explicit rule for cracks, broken/missing tiles, joints, curb edges, shadows, road surface, debris, and uncertain boundaries. Record disagreement and adjudicate rather than averaging subjective masks.
3. Review the nine excluded duplicate groups and severity conflict only for documentation; they stay excluded from this model. Do not silently choose a preferred conflicting target.
4. Include intact scenes in later data acquisition before product use. The existing prepared split has no clean-path negative class and cannot evaluate false alerts on normal paths.

### Controlled experiment sequence

Use only the existing group-aware train and validation manifests for fitting/model selection. The historical test metrics may be cited as prior exploratory results, but the test set must not be re-run to tune models, resolution, epochs, or thresholds.

1. Run the existing segmentation-only MobileNetV3-Small U-Net once as a reproducibility baseline, but save to a **new, uniquely named output directory**; do not overwrite `pune_footpath_separate_v1`.
2. Compare, one factor at a time, (a) 384 px vs. 512 px/tiles, (b) MobileNetV3-Large U-Net, then (c) ResNet-18 U-Net/FPN. Keep augmentations and split fixed for the first comparison. Any downloaded pretrained weight must pass the license/provenance gate first; do not fetch one implicitly during training.
3. Train segmentation only. Use AdamW, decoder/head LR around `3e-4`, encoder LR around `1e-5` to `3e-5` if using cleared pretrained weights; if training from scratch, use one uniform LR selected on validation. Weight decay around `1e-4`; warmup then cosine or ReduceLROnPlateau. Train up to 40 epochs with early stopping after 8–10 epochs without validation improvement. Record exact configurations/seeds and save best and last checkpoints separately.
4. Start loss at `0.5 * BCEWithLogitsLoss(pos_weight=3–5, estimated only on training masks) + 0.5 * soft Dice`. Compare a focal/Tversky or boundary-aware term only if the baseline error review supports it. Do not assume a larger positive weight will fix ambiguous targets. Log train loss, validation loss, train/validation Dice and precision/recall each epoch.
5. Augment training only. Use horizontal flip if camera semantics remain plausible; avoid vertical flips because they invert ground/sky and road-footpath layout. Use small rotations (about ±5°), realistic mild perspective/scale/crop, brightness/contrast, slight blur/compression. Apply geometric transforms identically to image and mask; use nearest-neighbor for binary masks and background fill. Do not add synthetic cracks or alter mask geometry.
6. Select checkpoint on validation mean-image Dice, while also reviewing micro Dice, precision, recall, boundary F-score, and per-image failures. Tune the final probability threshold on validation only using a threshold grid fixed before the run; report the selection objective. Since the validation set is small and already used repeatedly, avoid running a broad architecture sweep or claiming independent confirmation from it.
7. Do not make another score claim on the existing held-out test set. Because prior exploratory runs have already accessed it, establish a **new, separately collected and scene/route-held-out blind evaluation cohort** before any final model claim or deployment review. The task asks that existing splits remain unchanged; this new cohort would be additional, not a replacement or rewrite of the prepared split.

### Evaluation and reporting

On validation during development, report pooled micro Dice/IoU, mean-image Dice/IoU, pixel precision/recall, boundary F-score or tolerance-based boundary IoU, and per-image metric distributions. Show FP and FN overlays for fixed validation samples. Once a new blind test cohort exists and the model is selected, evaluate once and report bootstrap confidence intervals grouped by scene/route, plus results for intact paths and hard conditions (night/shadow, texture, distance, obstruction, scale).

Do not choose threshold on test data. Do not compare only micro Dice: large masks dominate pooled pixel metrics, while mean-image metrics reveal image-level instability. Predefine an acceptable false-alert and miss rate with the intended inspection workflow before the final blind evaluation; no deployment threshold can be inferred from the current exploratory numbers.

## 6. Risks and limits

- **Label construct risk:** reviewers may disagree about what counts as damaged footpath area. A high pixel score against inconsistent targets would not prove an accurate field tool.
- **Data coverage risk:** 565 images from one Pune collection, no clean negatives, and no route/device metadata limit external validity.
- **Selection optimism:** the existing test set has already been used by prior experiments and is no longer a fully untouched benchmark. Validation is also small and has already informed earlier choices.
- **Resolution/memory tradeoff:** higher resolution may retain defects but increases GPU activation memory; 6 GB VRAM may require batch 1, AMP, checkpointing, or tiles. Tiling can create crop-edge artifacts and must be evaluated with full-image stitching.
- **Pretraining rights:** model code, pretrained checkpoint, source training data, and Pune dataset permissions are separate gates. Do not use a weight solely because a library can download it.
- **Metric limitation:** Dice/IoU do not quantify walking safety, passability, severity, or structural cause. The failed severity classifier is not a fallback.
- **Product scope:** a segmentation result only estimates the visible region matching the annotation definition; it is not a personal-safety or crime assessment.

## 7. Exact next implementation steps

1. Have two reviewers adjudicate the existing training/validation mask sample and write the positive-region rubric; capture disagreements and do not alter test annotations.
2. Create a new experiment script/output namespace that reads the current train and validation CSVs unchanged, trains only segmentation, and logs validation loss plus qualitative validation overlays. Do not overwrite existing scripts/checkpoints unless changes are isolated under a new script and output directory.
3. Confirm Windows administrator/IT approval for an isolated CUDA PyTorch environment; preserve the current CPU environment and follow official PyTorch selection/verification instructions. Stop if security controls block approved installation.
4. After the environment and weight-license gates pass, run the baseline replication then the 384-pixel MobileNetV3-Large U-Net. Compare ResNet-18 U-Net/FPN only if the first comparison yields useful validation evidence.
5. Select all settings and threshold from validation only. Do not open or re-evaluate the existing test set for selection. Arrange a new external, scene-held-out test cohort before making performance claims.
6. Keep the model experimental unless annotation agreement, clean-negative performance, and a new blind evaluation meet pre-agreed field-use criteria. Do not integrate it into the application yet.

## Current decision

| Question | Finding |
|---|---|
| Are image and mask coordinates aligned? | Programmatic alignment passes all audited pairs after EXIF orientation; visual sample overlays show no clear systematic geometric shift. |
| Are masks ready as precise damage boundaries? | Not established. Technical binarization is stable, but the review sample and conflicting duplicate masks indicate unresolved annotation semantics/consistency. |
| Why is best test micro Dice 0.414? | The saved evidence supports low data scale, 256 px downsampling, random initialization, missing clean negatives, inconsistent-looking target granularity, and generalization/split uncertainty. Training may also have been too short; logs are insufficient to diagnose classic overfit. |
| Best next architecture? | Segmentation-only U-Net with MobileNetV3-Large encoder at 384 px first, with a current MobileNetV3-Small replication baseline; compare ResNet-18 U-Net/FPN if warranted. Pretrained weights are conditional on license review. |
| Is the RTX 4050 usable in this Python environment? | No. Driver sees the GPU, but Torch/TorchVision are CPU-only. An approved isolated CUDA-enabled environment appears technically feasible, subject to exact version matching and Windows policy. |
| Is deployment appropriate now? | No. Preserve the checkpoints as research artifacts; do not integrate the Pune segmentation or severity model. |
