# SafeWalk Infrastructure AI Completion Plan

**Prepared:** 2026-12-02  
**Scope:** Pune footpath damage segmentation and a future streetlight physical-damage model. This is a planning assessment only. No models were trained, no datasets were downloaded, and no weights or APIs were changed.

## Executive assessment

- The Pune data supports a segmentation task in principle, but the current evidence is insufficient for deployment. The best separate segmentation experiment scored **0.414 test micro Dice** (mean-image Dice **0.340**, precision **0.354**, recall **0.498**). The result is materially weak and comes from a small, limited dataset whose test set has already been consulted across experiments.
- The severity classifier is not usable: the separate classifier and multitask classifier both output **medium for all 88 test images**. Class weighting/sampling did not solve the collapse.
- No reviewed public streetlight physical-damage dataset currently clears the intended commercial-use rights gate. A promising Roboflow project advertises CC BY 4.0, but does not identify image provenance or explain its single “Damaged” label. Do not use it commercially until the source image and annotation rights are confirmed.
- The RTX 4050 Laptop GPU is visible to NVIDIA's driver, but the active Python environment has a CPU-only PyTorch build. CUDA training is not currently available to PyTorch. Do not bypass Windows security controls to change that.
- **Deployment decision:** Do not deploy either Pune model or any streetlight-damage model. Keep the existing RDD2022 YOLO model as its separately scoped road-damage detector; it does not measure crime or personal safety.

## 1. Existing Pune data and experiments

### Dataset and split

The audited Pune v2 preparation has 583 source samples. Eighteen samples in nine duplicate-image groups were excluded because duplicates had conflicting masks or severity labels. The usable set has 565 samples split by image group into 390 train, 87 validation, and 88 test images. The available severity counts are:

| Split | Low | Medium | High | Total |
|---|---:|---:|---:|---:|
| Train | 86 | 175 | 129 | 390 |
| Validation | 21 | 37 | 29 | 87 |
| Test | 21 | 37 | 30 | 88 |

The data has no normal/undamaged class and lacks route/capture metadata. Grouping exact/near duplicate images prevents a basic form of leakage, but does not establish geographic or scene independence. A model trained on these images cannot be assumed to generalize across Pune streets, other Indian cities, capture devices, or lighting conditions.

### Mask suitability and preprocessing

The masks are technically usable as **binary semantic segmentation targets**: image-mask dimensions match after EXIF orientation handling; masks are nonempty; source masks are predominantly PNG with some JPEG; the audit found no ambiguous gray-band pixels at the reviewed thresholds, and thresholding around 128 was stable. Preprocessing resizes images with aspect-preserving letterboxing and bicubic interpolation, resizes masks with nearest-neighbor interpolation, and treats padding as background. This avoids soft labels and geometric misalignment in the cached training representation.

This is not a full annotation-quality certification. The audit was not a fresh expert re-annotation of every pixel. JPEG edge artifacts and the excluded conflicting duplicate groups show that source-label ambiguity remains possible. The masks indicate damaged regions, not necessarily actionable defect categories or severity boundaries. Lack of normal images also means the model has not been shown to reject intact paths reliably.

### Why the best test micro Dice is only 0.414

The separate segmentation experiment reached micro Dice **0.413754** at its validation-selected threshold of **0.725**, with mean-image Dice **0.339971**, precision **0.353639**, recall **0.498494**, and IoU **0.261** on 88 test images. The recorded confusion totals were approximately 283,552 true-positive pixels, 518,261 false-positive pixels, and 285,265 false-negative pixels. The model therefore both over-marks non-damaged pixels and misses damaged pixels; it is not simply a conservative threshold problem.

The experiment used a randomly initialized model and only 390 training samples. It trained at 256-pixel input size, which can erase narrow cracks and small edge defects. A compact encoder/decoder has limited context and feature capacity for thin or subtle damage. The validation Dice was still improving near the saved epoch, so the run may also have been under-optimized; however, training longer alone cannot compensate for limited data, domain coverage, weak feature initialization, or label ambiguity. The validation split is small, so apparent improvements need repeated group-aware validation rather than a single curve.

The 0.414 score is not proof that masks are intrinsically unsuitable: their technical alignment and binary properties are reasonable. It is evidence that this training setup and data scale have not produced dependable segmentation. The test set has already been evaluated by several exploratory runs; it is no longer a pristine one-shot benchmark. Do not use it repeatedly to tune future decisions. Establish a new blind external test set before claiming generalization.

### Severity collapse and imbalance

The original multitask run reported severity accuracy **0.420**, balanced accuracy **0.333**, macro F1 **0.197**, and predicted **medium for every test image**. The separate severity run with weighted sampling also predicted medium for all 88 images. Class counts are imbalanced (medium is the largest class), but a constant-medium prediction is more severe than a modest imbalance penalty: balanced accuracy of 0.333 is chance level for three classes. The 565-sample dataset is too small to support a reliable three-way severity estimate without stronger labels, more examples, and evidence that annotators can consistently distinguish severity from the image.

Do not report severity to users as an established model output. If severity remains a product requirement, first define an observable rubric, assess inter-annotator agreement, collect more independently grouped examples per class, and include an abstain/uncertain outcome. Use class-weighted cross entropy or balanced sampling only after confirming the labels are valid; neither is a substitute for sufficient examples.

### Recommended footpath approach

Keep **semantic segmentation** as the primary formulation because pixel masks already exist and the desired output is the damaged area. Object detection boxes discard mask detail and would require reliable box labels; it is appropriate only if the product requirement changes to coarse localization of discrete defects.

Before a new run:

1. Visually review a stratified sample of image/mask overlays, all conflict-related duplicate groups, and JPEG masks; document a damage boundary rubric and correct only with independent review.
2. Collect clean-path negatives and a broader, geographically diverse set. Define scene/route/device groups and reserve a **new external blind test** before model work; keep it locked until a single final evaluation.
3. Establish repeatable group-aware validation on development data. Compare the current baseline to a higher-resolution **U-Net/FPN or DeepLabV3+-style encoder-decoder**, with tiled/cropped inference considered for thin defects. Start at 384 pixels and profile memory; test larger crops/tiles only if viable.
4. Use a pretrained encoder only after verifying the exact weight artifact's license, source, and commercial permission. The current experiments were randomly initialized. If no suitable weights pass review, retain a from-scratch baseline and prioritize acquiring data rather than treating architecture changes as a guarantee.
5. Use synchronized geometric transforms on images and masks (horizontal flips only if plausible for the task, modest rotations/perspective, scale/crop); use nearest-neighbor mask transforms. Apply realistic brightness/contrast, mild blur, and compression to images only. Do not use transformations that invent/remove damage or turn mask edges into soft labels.
6. Compare BCE plus Dice against a justified focal/Tversky or boundary-aware variant. Handle positive-pixel scarcity through loss weighting or balanced crops based on training data only. Select the probability threshold using validation data only.
7. Evaluate per-image Dice/IoU, pooled Dice/IoU, precision, recall, boundary quality, and false-positive area on intact paths. Report confidence intervals across groups and the locked external test once. Set acceptance criteria with the intended maintenance workflow before testing.

## 2. Streetlight physical-damage data review

The search below found operational-status and pole datasets, but **no public candidate was cleared for commercial training of a physical streetlight-damage model**. A dataset page's license badge is not sufficient where the rightsholder and provenance of embedded third-party images are unclear. Image rights and annotation rights must both be established; the permission should explicitly cover model training, commercial deployment, and redistribution of trained weights.

| Candidate/source | Size and labels | Annotation / access | Rights assessment and decision |
|---|---|---|---|
| [StreetLampPole, Roboflow Universe](https://universe.roboflow.com/jeong-yeonsu/streetlamppole) | 993 images; one object-detection class, `Damaged`; 4 dataset versions. | Box detection; project page offers previews and dataset access/forking. | Project lists CC BY 4.0, which is a commercial-permitting attribution license at the project level. However, its description is empty and it gives no image provenance or separate image/annotation rights chain. **Hold/reject for intended commercial training until the author confirms source image rights, annotation ownership, commercial ML training, and weight redistribution in writing.** A single generic damage class also does not establish poles/head/wiring coverage. |
| [Comprehensive Dataset for Urban Streetlight Analysis (Chennai)](https://arxiv.org/abs/2407.01117) and [author repository](https://github.com/Team16Project/Street-Light-Dataset) | Paper describes over 800 high-resolution Chennai-area images, grouped as functional/non-functional. | Directory-level binary labels; repository exposes raw and resized image folders. | No dataset image license or annotation license was found in the cited paper/repository. Functionality is not physical-damage annotation. **Reject for commercial use unless explicit rights are granted.** |
| [UMBRELLA / StreetCare (Bristol)](https://zenodo.org/records/6046759) | Approximately 350,000 JPEG images from 140 pole-mounted cameras over about six months. Record provides a 1 GB example subset (one week, 17 columns) and a 158.2 GB complete archive. Labels concern lamp operation ON/OFF, not damage. | Images plus CSV occurrence/status metadata; time and node/pole context are available. Dataset record is downloadable from Zenodo. | Zenodo record states CC BY 4.0 for the deposited record. This is a potential **separate operational-state research source**, subject to attribution and checking the files/metadata and any third-party/privacy conditions. **Not a physical-damage dataset** and not a substitute for damage labels. No files were downloaded. |
| [OHL-UK utility-pole dataset](https://doi.org/10.15129/df7cc895-1091-4cd6-bf2c-7b5ebd203e55) | Large ground-level utility-pole imagery; annotations focus on wooden poles, warning signs, and lean/geometry rather than streetlight damage. | COCO-style detection/segmentation files; source record lists CC BY 4.0. | Task mismatch, and the imagery is reported as Google Street View-derived; the dataset record alone does not clearly establish commercial reuse rights for the underlying provider imagery. **Do not use for commercial training without image-source permission.** |
| [Lamp-state detection on Hugging Face](https://huggingface.co/datasets/ngocleltt/lamp-state-detection) | Dataset card lists 1K–10K items and classes `lamp_on`, `lamp_off`, `lamp_occluded`; public viewer currently fails to build. | Preview shows YOLO-style normalized boxes; file-level access is listed. | Page lists CC BY 4.0, but source image provenance and separate annotation rights are not established in the visible card; labels are operating state, not physical damage. **Do not use for commercial training until provenance/rights are clarified; not damage data.** |

### Streetlight label definition and model choice

“Switched off” is an operating-state observation, not physical damage. Daytime imagery, scheduled dimming, a failed camera, occlusion, weather, or an expected control cycle can all look dark. A status model needs time-of-day/lighting context and a defined expected operating schedule, and must be allowed to report **unknown/occluded**. Do not merge OFF into a physical `damaged` class.

For physical inspection, define independent visible labels such as **fallen/leaning pole**, **detached or broken luminaire/head**, **visible exposed wiring**, and **other visible structural breakage**. Include intact/uncertain examples and do not infer hidden electrical condition. For a first pilot, a licensed pole/luminaire detector followed by defect detection on high-resolution crops is practical. Use boxes for distinct actionable defects; consider segmentation specifically for thin exposed wires or cracks only where masks can be labeled consistently. Require human review for any hazard indication.

The best immediate data path is a rights-cleared collection with an Indian municipal/utility partner: images captured under written permission, documented image rights, separately documented annotation rights, and a license explicitly covering commercial model training and trained-weight distribution. Capture negatives, multiple viewpoints/distances, day/night conditions, and each defined defect type. Avoid using crowd images or scraped street imagery without explicit rights. A small, rights-cleared pilot is more useful than a large but legally ambiguous dataset.

## 3. Runtime and hardware

Live environment inspection (no changes made):

| Component | Observed |
|---|---|
| Python | CPython 3.12.10 |
| PyTorch | 2.15.0+cpu |
| PyTorch CUDA build / runtime | None / `torch.cuda.is_available() == False` |
| cuDNN available through PyTorch | No |
| GPU / driver | NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB reported; NVIDIA driver 610.91; CUDA UMD 13.3 |

The hardware exists, but the installed PyTorch package cannot use it. For a future training environment, use an organization-approved CUDA-enabled PyTorch setup compatible with the installed driver, after ordinary IT/security approval. Verify `torch.cuda.is_available()`, the PyTorch CUDA build, and a small allocation before any training. Do not disable or bypass Windows Application Control or other security policy.

The 6 GB GPU is suitable for modest experiments, not large-batch high-resolution training. Start with batch size 2–4 at 256–384 pixels, mixed precision where numerically stable, gradient accumulation if useful, and checkpointing. Profile a single batch before settling settings; tiled inference can preserve detail while controlling memory. GPU availability does not resolve the data/label limitations.

## 4. Training, evaluation, and safety controls

- Keep group-aware train/validation/test boundaries and split duplicate scenes by group. Use training data for gradient updates, validation for checkpoints/thresholds/hyperparameters, and one locked test evaluation after selection.
- The existing Pune test set has already been used by exploratory evaluations. Treat those metrics as exploratory; create an untouched external test cohort before a deployment claim.
- For class imbalance, first report counts and per-class validation results. Use inverse-frequency class weights, balanced batches, or carefully capped sampling only on training data. Report per-class recall/precision and macro metrics; never select from accuracy alone.
- For streetlight boxes, report per-class AP50 and AP50:95, precision/recall, and performance by distance, day/night, occlusion, and location. For masks, report pooled and per-image Dice/IoU plus boundary metrics and intact-scene false positives. Include group-level uncertainty intervals.
- Set validation-only confidence thresholds against an explicitly defined operating cost. Allow abstention for low confidence, occlusion, out-of-distribution views, or ambiguous labels. Do not translate a detection into an emergency or safety guarantee.
- Record exact dataset snapshots, licenses, source provenance, annotation instructions, split manifests, code/dependency versions, model artifact provenance, and metrics with every experiment. Store all experiments separately and preserve existing checkpoints/evaluations.

## 5. Future API integration (planning only)

No API changes are made by this plan. Once a model passes data rights, validation, external testing, and operational review, integrate it as a separate, versioned infrastructure-inspection result while preserving existing API response compatibility. Return the visible class/region, calibrated confidence or `unknown`, and model/version metadata. Keep operational light state separate from physical damage. Provide user-facing language that reports only what is visible in the submitted image; do not present infrastructure condition as a crime or personal-safety prediction. Retain human review and an escalation path for possible exposed wires or fallen structures.

## 6. Ordered implementation plan

1. **Clear data rights first.** Obtain written source-image and annotation provenance and explicit commercial training/deployment/weight-redistribution permission for any candidate. Until then, do not download or train on the unverified candidates.
2. **Secure a rights-cleared streetlight pilot.** Agree on defect definitions, capture protocol, annotation rubric, privacy handling, and a commercially usable license with a utility/municipal partner. Include both intact and damaged assets and an independent annotator review.
3. **Create a fresh blind evaluation design.** For Pune, add clean-path examples and scene/route groups, then reserve a new city/route/device-separated test cohort. For streetlights, split by pole/location and capture session, not adjacent frames.
4. **Repair/verify labels.** Audit Pune overlays and conflicts; annotate streetlight defect boxes (and only necessary masks) with an agreed rubric. Track uncertain and occluded cases separately.
5. **Prepare an approved CUDA environment.** Keep Windows security controls intact; validate RTX 4050 access with the approved CUDA-enabled framework environment.
6. **Run separated development experiments.** Tune Pune segmentation and any optional severity research independently. Build streetlight physical-damage detection as its own model; evaluate operational ON/OFF separately only if required and rights-cleared.
7. **Select on validation only.** Choose architecture, thresholds, augmentations, sampling and checkpoints using group-aware validation. Save each experiment and its configuration separately.
8. **Perform one locked final evaluation per selected model.** Report per-class metrics, group-level uncertainty, failure examples, licensing manifest, and limitations. If it misses predefined acceptance targets, do not integrate.
9. **Integrate only approved models.** Add versioned outputs with safe uncertainty behavior and regression tests while retaining existing routes and model artifacts.

## Current readiness summary

| Component | Status | Reason |
|---|---|---|
| Pune mask data | Research-ready with caveats | Binary aligned targets and group splits exist, but expert label review, negatives, coverage, and an untouched external test are missing. |
| Pune segmentation | Experimental; not deployable | Best test micro Dice 0.414 and mean-image Dice 0.340; error rates remain high and test reuse limits confidence. |
| Pune severity | Not usable | Predicts medium for every test image, with chance-level balanced accuracy. |
| Public streetlight physical-damage data | No candidate cleared | Public candidates are either task-mismatched or do not establish commercial rights for both source images and annotations. |
| Streetlight ON/OFF data | Potentially usable for a separate task | StreetCare is CC BY 4.0 on its record, but labels operation, not physical condition; validate dataset-level obligations and task scope before use. |
| RTX 4050 training | Hardware present; PyTorch GPU unavailable | Current PyTorch is CPU-only; an approved CUDA-capable environment is a prerequisite. |
| Deployment | Not appropriate for Pune or streetlight damage | Data, metrics, reliability, and licensing gates are not met. Existing RDD2022 road-damage model remains separately scoped. |
