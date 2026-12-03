# SafeWalk infrastructure dataset audit

**Audit passed:** False
**Training ready:** False

Unknown labels are counted separately and never converted to negatives.

Commercial-use gate: each registered source needs separate image and annotation license evidence. A non-cleared status or outstanding legal review blocks training readiness.

## Commercial rights register

| Source | Image license | Annotation license | Status | Commercial use | Modification/annotation | ML training | Deployment | Weight redistribution | Legal review |
|---|---|---|---|---|---|---|---|---|---|
| indian_footpath_zenodo_v2 | CC BY 4.0; v2 LICENSE.txt expressly covers images and associated material | CC BY 4.0; v2 LICENSE.txt expressly covers annotations and associated material | candidate_cleared | yes_explicit_license_any_purpose_including_commercial | yes_CC_BY_4_0_adapt_share | yes_computational_use_and_adaptation_permitted | yes_with_attribution_and_license_notice | yes_as_adaptation_under_CC_BY_4_0_with_attribution; legal_review_recommended_for_product_release | no |
| umbrella_streetlight_example | CC BY 4.0 (Zenodo record; image archive included) | CC BY 4.0 (Zenodo record/CSV metadata; paper describes ON/OFF operational and fault labels) | candidate_cleared | yes_CC_BY_4_0 | yes_CC_BY_4_0 | yes | yes_with_attribution | yes_with_attribution_and_notice; counsel_review_recommended | no |

Commercial status is a rights-screening gate, not a legal guarantee. Check obligations and evidence URLs in `sources.csv` and `DATASETS.md`.

| Split | Images | Groups | Class | Positive | Negative | Unknown |
|---|---:|---:|---|---:|---:|---:|
| train | 1625 | 401 | normal_infrastructure | 0 | 0 | 1625 |
| train | 1625 | 401 | damaged_footpath | 390 | 0 | 1235 |
| train | 1625 | 401 | blocked_footpath | 0 | 0 | 1625 |
| train | 1625 | 401 | flooding | 0 | 0 | 1625 |
| train | 1625 | 401 | broken_streetlight | 12 | 1223 | 390 |
| train | 1625 | 401 | missing_sign | 0 | 0 | 1625 |
| train | 1625 | 401 | damaged_road | 0 | 0 | 1625 |
| validation | 475 | 76 | normal_infrastructure | 0 | 0 | 475 |
| validation | 475 | 76 | damaged_footpath | 87 | 0 | 388 |
| validation | 475 | 76 | blocked_footpath | 0 | 0 | 475 |
| validation | 475 | 76 | flooding | 0 | 0 | 475 |
| validation | 475 | 76 | broken_streetlight | 20 | 368 | 87 |
| validation | 475 | 76 | missing_sign | 0 | 0 | 475 |
| validation | 475 | 76 | damaged_road | 0 | 0 | 475 |
| test | 451 | 78 | normal_infrastructure | 0 | 0 | 451 |
| test | 451 | 78 | damaged_footpath | 88 | 0 | 363 |
| test | 451 | 78 | blocked_footpath | 0 | 0 | 451 |
| test | 451 | 78 | flooding | 0 | 0 | 451 |
| test | 451 | 78 | broken_streetlight | 24 | 339 | 88 |
| test | 451 | 78 | missing_sign | 0 | 0 | 451 |
| test | 451 | 78 | damaged_road | 0 | 0 | 451 |

Missing files: 0
Corrupt images: 0
Duplicate image rows: 0
Perceptual-hash close pairs (includes same-split repeats): 18712; cross-split candidates reviewed as distinct: 169

## Remaining issues

- fewer than 10 known positive labels per class in each split: {'normal_infrastructure': {'train': 0, 'validation': 0, 'test': 0}, 'blocked_footpath': {'train': 0, 'validation': 0, 'test': 0}, 'flooding': {'train': 0, 'validation': 0, 'test': 0}, 'missing_sign': {'train': 0, 'validation': 0, 'test': 0}, 'damaged_road': {'train': 0, 'validation': 0, 'test': 0}}
