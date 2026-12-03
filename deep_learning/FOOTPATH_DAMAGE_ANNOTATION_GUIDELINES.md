# Pune Footpath Damage Annotation Guidelines

**Status:** Provisional standard for independent human review. Freeze after two reviewers and a pavement/footpath domain reviewer resolve the examples below. These guidelines do not assert new labels for existing samples and do not authorize edits to original masks or split manifests.

**Review state:** No human reviewer decisions or disagreements have been collected yet. The accompanying worksheet is blank for independent review; the disagreement procedure below is the proposed protocol, not a record of completed adjudication.

## 1. Annotation target

Create a **binary semantic mask** of visible, physical deterioration of the pedestrian footpath walking surface in the submitted image:

- `1` / foreground: pixels visibly belonging to a physical defect of the footpath surface, according to the categories below.
- `0` / background: visible surface that is intact or whose appearance alone does not establish physical damage, plus out-of-scope content.
- `uncertain`: a reviewer state, not a third damage class. Record the uncertain area or reason in the worksheet. Do not silently force it into positive or background. Resolve it by adjudication or exclude that sample/region from the gold training target until resolved.

Annotate what is visibly supported by the image, not inferred safety, severity, accessibility, cause, hidden structural condition, or legal responsibility. The mask describes visible surface damage only. It does not assess crime or overall personal safety.

## 2. What to mark

| Visible condition | Include in the binary damage mask when | Boundary rule |
|---|---|---|
| **Crack / fissure** | A visible split, fracture, or open crack is distinguishable from a normal paving joint, grout seam, texture, or shadow. | Trace the visible crack opening and visibly spalled edges at source resolution. Do not widen a hairline crack to make it easier for a model. If the crack cannot be reliably separated from a seam or compression artifact, mark uncertain. |
| **Broken / missing pavement** | A tile, slab, or concrete/asphalt surface is visibly fractured, chipped, fragmented, missing, or collapsed. | Mark the visibly broken material and exposed void/edge. Mark the full paving unit only when the unit itself is visibly compromised (for example, broken into pieces or missing). Do not fill the entire intact neighboring unit or surrounding walkway by default. |
| **Uneven / displaced surface** | A slab or block is visibly lifted, sunken, displaced, or settled relative to adjacent surface, with a clear physical discontinuity rather than only perspective or lighting. | Mark the displaced/settled material and the visible transition that demonstrates the defect. Do not mark ordinary slope, curb ramps, tactile paving relief, regular joints, or perspective foreshortening. |
| **Spalling / material loss / pothole-like break** | Surface material has visibly broken away, leaving a rough cavity, missing patch, or crumbled edge on the footpath. | Trace the exposed damaged footprint and visibly affected edge. Do not include loose litter or detached debris unless it forms part of the visible damaged pavement footprint. |
| **Broad damaged patch** | A continuous broad area is visibly cracked, broken, spalled, or otherwise materially deteriorated throughout the marked region. | Draw the outer limit of the demonstrably damaged material. Do not blanket an entire footpath, lane, paving zone, or image because damage is present somewhere inside it. If only scattered defects are visible, mark separate components rather than the intervening intact surface. |

These are visual review categories; the dataset target remains one combined binary class unless a separately approved labeling schema is created. Do not assign severity from appearance under this rubric.

## 3. What not to mark

Leave background (`0`) when the surface appears intact or when there is no visible evidence of physical damage. In particular, do not mark:

- Ordinary joints, grout lines, tactile paving patterns, brick/paver patterns, textured concrete, grooves, or expected surface finish.
- Dirt, dust, leaves, litter, stains, wetness, discoloration, normal wear, shadow, glare, blur, compression noise, or camera artifacts by themselves.
- A road, driveway, parking area, curb, wall, tree pit/soil, construction material, or debris outside the designated pedestrian footpath surface. If the footpath/road boundary cannot be located, record uncertainty rather than guessing.
- A smooth surface that only appears sloped or narrow because of perspective, or an intentional ramp/transition without visible breakage.
- Damage that is hidden, inferred from the severity label, or outside the frame.

This dataset has no confirmed whole-image clean-path negative examples: all audited source masks were nonempty. An unmarked region in an image with a positive mask is only a **candidate normal-looking region**, not a verified negative example. Reviewers must not convert an entire image to “normal” based only on an empty-looking crop.

## 4. Boundary and image-level rules

1. Work from the EXIF-corrected, original-resolution image and its paired source mask. Use the same orientation for both. Do not judge thin marks only from a contact-sheet thumbnail or 256-pixel training cache.
2. Mark the visible defect footprint, not a fixed-size halo around it. Do not dilate cracks or fill background gaps for convenience.
3. Keep a narrow crack's natural visible width. Include visibly fractured/spalled material at its edge, but not adjacent intact paving.
4. For a broken unit, include the damaged unit only if its integrity is visibly affected; do not automatically include a full unit because one small corner is chipped.
5. For broad regions, trace transitions supported by visible material change, fracture, displacement, or material loss. If a defensible boundary cannot be drawn, record uncertain and request adjudication.
6. Use separate components for separate defects. Do not bridge intact pavement between defects.
7. Review every visible footpath area that can be judged. If an area is occluded, blurred, too distant, overexposed, or out of frame, record it as unassessable in the review notes; do not treat it as confirmed normal.
8. The provided binary mask has no ignore/uncertainty class. Keep uncertainty in the worksheet/sidecar review record; do not encode it by changing original masks. Any future gold-mask revision must be stored as a new, versioned artifact with an uncertainty/ignore sidecar if unresolved pixels are retained.

## 5. Ambiguous images

Mark the sample or region `uncertain` when one or more applies:

- It is unclear whether a line is a crack or an ordinary construction joint, seam, stain, or shadow.
- Apparent height change may be perspective, a normal tactile pattern, or an intentional curb/ramp transition.
- The image does not clearly distinguish footpath from road/driveway/curb.
- The possible defect is too small, distant, blurred, occluded, or poorly exposed to outline consistently.
- The mask boundary includes intact paving or road but the correct physical-defect extent is not clear from the image.
- Two trained reviewers disagree about damage presence, defect type, scope, or boundary.

Do not add a speculative label. Keep the original annotation and worksheet unchanged; record the disagreement. Exclude an unresolved row or region from training/evaluation targets until resolved, rather than making a guessed mask.

## 6. Two-reviewer procedure and disagreement resolution

1. Assign each review-sheet row to **Reviewer A and Reviewer B independently**. Hide the source severity label, model predictions, other reviewer's judgment, and prior conclusions. Each reviewer uses the original image and source mask.
2. For each image, record: visible defect type(s), whether damage is visible (`yes/no/uncertain`), whether the existing mask is underinclusive/adequate/overinclusive/uncertain, boundary clarity, whether normal-looking unmarked surface is present, confidence (1–5), and notes.
3. Reviewers must call out likely scope errors explicitly: mask on ordinary seam/texture, road/curb included, intact paving included, visible defect omitted, or boundary not reproducible.
4. Any disagreement on damage presence, type, footpath-vs-road scope, mask adequacy, or an important boundary triggers adjudication. A low confidence (1–2) or `uncertain` response from either reviewer also triggers adjudication.
5. A third reviewer with civil/pavement or accessible-footpath domain knowledge adjudicates from the source image and both independent notes. The adjudicator records the decision and reason; reviewers do not negotiate silently or change their independent entries.
6. If the adjudicator cannot resolve a sample, retain the disagreement as unresolved and exclude that sample/region from gold training labels. Do not average two incompatible masks.
7. If a corrected mask is authorized later, preserve the original file byte-for-byte; store a versioned reviewed mask in a separate directory with reviewer IDs, date, rubric version, and reason for change. Do not change prepared CSV manifests as part of this current review task.

## 7. Existing mask suitability finding

The structural audit is favorable for alignment and binary encoding: all audited image-mask dimensions match after EXIF correction; masks are nonempty; threshold 128 is stable; JPEG-compressed masks have near-edge gray pixels but no pixels in the audited 32–223 ambiguity band; transforms use nearest-neighbor mask resize. This means the files are technically readable as binary masks.

The sampled train/validation sheet shows a separate semantic issue. Some examples appear to trace thin crack-like marks, while others include broad areas, full pavement patches, or narrow strips along a curb/edge. In some scenes it is not obvious whether the marked pixels are the footpath, road/curb, a normal construction seam, displaced pavement, or a broader deteriorated region. A mask can be perfectly aligned and still be inconsistent about what the foreground means.

**Decision:** The current masks are suitable as source material for human review and provisional experiments, but they are **not yet validated gold annotations for this standard**. Require independent expert review of all rows intended for a final training/evaluation corpus; re-annotate only the samples/regions rejected or changed by adjudication, in a separate versioned artifact. Do not modify the existing masks or manifests during this review. There are no verified clean whole-image negative samples, so collect or independently review such negatives separately before making a false-positive or deployment claim.

## 8. Review sheet scope and candidate examples

The accompanying [visual review sheet](review/FOOTPATH_DAMAGE_REVIEW_SHEET.jpg) and [two-reviewer worksheet](review/FOOTPATH_DAMAGE_REVIEW_WORKSHEET.csv) contain 12 samples: six from the prepared train split and six from prepared validation. They use the paired original images/masks and show original, binary mask, and red overlay. No prepared-test samples or images from rows whose source partition is `Test` were used. The contact sheet was sampled to include a range of mask sizes and shapes; it is not a random quality estimate and its hints are not labels.

Candidate review prompts (not assigned categories):

| Sheet ID | Prepared split | Sample | Review question |
|---|---|---|---|
| 01 | Train | `Train/7040.jpg` | Tiny mask on an otherwise ordinary-looking paver path; can a defect be confirmed at source resolution? |
| 02 | Train | `Train/7000.jpg` | Thin branching lines on a concrete surface; crack versus joint/texture? |
| 03 | Train | `Train/7014.jpg` | Boundary-crossing thin mark; is it a footpath defect and where is the footpath boundary? |
| 04 | Train | `Train/7011.jpg` | Very broad foreground region; is the whole marked region visibly damaged and within scope? |
| 05 | Train | `Train/KGD02113.jpg` | Uneven/displaced-looking paving and debris; which material, if any, is physically damaged? |
| 06 | Train | `Train/3056.jpg` | Narrow crack-like gap and apparent depression; how should the defect extent be outlined? |
| 07 | Validation | `Val/6004.jpg` | Mostly ordinary-looking pavers with a small edge target; is damage visible? |
| 08 | Validation | `Train/3062.jpg` | Small target in a broad scene; does the source-resolution image support a label? |
| 09 | Validation | `Train/1041.jpg` | Thin mark near paving/road context; confirm surface type and defect evidence. |
| 10 | Validation | `Train/3035.jpg` | Mask follows a footpath edge/curb while broken material is visible; is mask scope appropriate? |
| 11 | Validation | `Train/7049.jpg` | Broad multi-unit region over broken-looking paving; does the full region meet the standard? |
| 12 | Validation | `Train/6019.jpg` | Several separated regions; distinguish pavement damage from ordinary surface or incidental material. |

Each worksheet sample is duplicated into independent A/B rows. The `review_focus_question` is only a prompt to inspect; no category or correctness has been prefilled. Rows are source-review candidates, not image-level clean negatives.

## 9. Review outcome required before training

Do not promote the current binary masks to final labels until the two-reviewer pass is complete and all disagreements are adjudicated. Summarize agreement for damage presence, defect type, mask scope, and boundary clarity. If disagreements cluster around broad patches, seams, curb/road scope, or severity/normal distinctions, revise this rubric and re-review the affected development samples before producing any new gold-mask version. Keep the prepared test split out of this rubric-development exercise; freeze the rubric before any separate future test-annotation audit.
