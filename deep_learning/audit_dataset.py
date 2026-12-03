"""Audit SafeWalk classifier manifests without repairing or inventing labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from deep_learning.train import CLASS_NAMES, SPLITS

UNKNOWN = {"", "?", "unknown", "unlabeled", "unlabelled", "na", "n/a"}
MANIFEST_COLUMNS = ["image_path", "group_id", "source_id", "label_policy_version", "review_status", *CLASS_NAMES]
RIGHTS_COLUMNS = ["image_license_id", "annotation_license_id", "commercial_status",
                  "commercial_use", "modification_annotation", "ml_training",
                  "commercial_deployment", "weight_redistribution", "obligations",
                  "rights_evidence_url", "legal_review_required"]


def perceptual_hash(image: Path) -> int:
    import cv2
    import numpy as np
    pixels = np.frombuffer(image.read_bytes(), dtype=np.uint8)
    decoded = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise ValueError("image decode failed")
    low = cv2.dct(cv2.resize(decoded, (32, 32)).astype(np.float32))[:8, :8]
    threshold = float(np.median(low.flatten()[1:]))
    result = 0
    for bit, value in enumerate(low.flatten()):
        result |= int(value > threshold) << bit
    return result


def audit(data_dir: Path, min_per_class: int = 10) -> dict:
    data_dir = data_dir.resolve()
    issues: list[str] = []
    source_path = data_dir / "sources.csv"
    sources: dict[str, dict] = {}
    commercial_rights: list[dict] = []
    near_duplicate_reviews: dict[tuple[tuple[str, str], tuple[str, str]], dict] = {}
    review_path = data_dir / "near_duplicate_reviews.csv"
    if review_path.exists():
        with review_path.open(newline="", encoding="utf-8-sig") as f:
            for review in csv.DictReader(f):
                left = (review.get("split_a", "").strip(), review.get("image_path_a", "").strip())
                right = (review.get("split_b", "").strip(), review.get("image_path_b", "").strip())
                if all(left) and all(right):
                    near_duplicate_reviews[tuple(sorted((left, right)))] = review
    if source_path.exists():
        with source_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"source_id", "source_url", "license_id", "attribution"}
            if not required.issubset(reader.fieldnames or []):
                issues.append("sources.csv is missing one or more required provenance columns.")
            missing_rights_columns = set(RIGHTS_COLUMNS) - set(reader.fieldnames or [])
            if missing_rights_columns:
                issues.append(f"sources.csv is missing commercial-rights columns: {sorted(missing_rights_columns)}")
            for row_no, row in enumerate(reader, 2):
                sid = (row.get("source_id") or "").strip()
                if not sid or any(not (row.get(k) or "").strip() for k in ("source_url", "license_id", "attribution")):
                    issues.append(f"sources.csv:{row_no}: incomplete source provenance.")
                elif sid in sources:
                    issues.append(f"sources.csv:{row_no}: duplicate source_id {sid!r}.")
                else:
                    sources[sid] = row
                    rights = {key: (row.get(key) or "").strip() for key in RIGHTS_COLUMNS}
                    rights["source_id"] = sid
                    commercial_rights.append(rights)
                    missing_rights = [key for key in RIGHTS_COLUMNS if not rights[key]]
                    if missing_rights:
                        issues.append(f"sources.csv:{row_no}: incomplete commercial-rights evidence: {missing_rights}.")
                    if rights.get("commercial_status", "").lower() not in {"candidate_cleared", "cleared"}:
                        issues.append(f"sources.csv:{row_no}: commercial rights status is not cleared ({rights.get('commercial_status') or 'missing'}).")
                    if rights.get("legal_review_required", "").lower() not in {"no", "false"}:
                        issues.append(f"sources.csv:{row_no}: legal review remains required for commercial use/weights.")
    else:
        issues.append("sources.csv is missing.")

    totals = {split: {"images": 0, "groups": 0, "positive": {}, "negative": {}, "unknown": {}}
              for split in SPLITS}
    group_splits: dict[str, str] = {}
    hashes: dict[str, tuple[str, str]] = {}
    visual_hashes: list[tuple[int, str, str]] = []
    image_status = {"missing": 0, "corrupt": 0, "exact_duplicate": 0, "near_duplicate": 0,
                    "near_duplicate_reviewed_distinct": 0}
    missing_files: list[str] = []
    corrupt_files: list[str] = []
    group_sets = {split: set() for split in SPLITS}
    for split in SPLITS:
        for key in ("positive", "negative", "unknown"):
            totals[split][key] = {name: 0 for name in CLASS_NAMES}
        manifest = data_dir / f"{split}.csv"
        if not manifest.exists():
            issues.append(f"{split}.csv is missing.")
            continue
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not set(MANIFEST_COLUMNS).issubset(reader.fieldnames or []):
                issues.append(f"{split}.csv is missing required manifest columns.")
                continue
            for row_no, row in enumerate(reader, 2):
                rel = (row.get("image_path") or "").strip()
                p = Path(rel)
                if not rel or p.is_absolute() or ".." in p.parts:
                    issues.append(f"{split}.csv:{row_no}: unsafe or empty image_path.")
                    continue
                image = (data_dir / p).resolve()
                if data_dir not in image.parents:
                    issues.append(f"{split}.csv:{row_no}: image path escapes data root.")
                    continue
                if not image.is_file():
                    image_status["missing"] += 1
                    missing_files.append(f"{split}:{rel}")
                    continue
                group = (row.get("group_id") or "").strip()
                sid = (row.get("source_id") or "").strip()
                if not group:
                    issues.append(f"{split}.csv:{row_no}: missing group_id.")
                else:
                    group_sets[split].add(group)
                    previous = group_splits.setdefault(group, split)
                    if previous != split:
                        issues.append(f"capture group {group!r} leaks across {previous}/{split}.")
                if sid not in sources:
                    issues.append(f"{split}.csv:{row_no}: unknown source_id {sid!r}.")
                if not (row.get("label_policy_version") or "").strip():
                    issues.append(f"{split}.csv:{row_no}: missing label_policy_version.")
                if (row.get("review_status") or "").strip().lower() not in {
                    "approved", "source_annotation_approved"
                }:
                    issues.append(f"{split}.csv:{row_no}: review_status is not an approved source annotation.")

                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if digest in hashes:
                    other_split, other_rel = hashes[digest]
                    image_status["exact_duplicate"] += 1
                    if (other_split, other_rel) != (split, rel):
                        issues.append(f"duplicate image appears in {other_split}:{other_rel} and {split}:{rel}.")
                else:
                    hashes[digest] = (split, rel)
                try:
                    image_hash = perceptual_hash(image)
                    for earlier_hash, earlier_split, earlier_rel in visual_hashes:
                        if (image_hash ^ earlier_hash).bit_count() <= 4 and (earlier_split, earlier_rel) != (split, rel):
                            image_status["near_duplicate"] += 1
                            if earlier_split != split:
                                pair_key = tuple(sorted(((earlier_split, earlier_rel), (split, rel))))
                                review = near_duplicate_reviews.get(pair_key)
                                if review and review.get("decision", "").strip() == "distinct_source_capture":
                                    image_status["near_duplicate_reviewed_distinct"] += 1
                                elif review and review.get("decision", "").strip() == "confirmed_duplicate":
                                    issues.append(f"confirmed duplicate across {earlier_split}:{earlier_rel} and {split}:{rel}.")
                                else:
                                    issues.append(f"possible near-duplicate across {earlier_split}:{earlier_rel} and {split}:{rel}; review and regroup.")
                    visual_hashes.append((image_hash, split, rel))
                except Exception:
                    image_status["corrupt"] += 1
                    corrupt_files.append(f"{split}:{rel}")

                labels_seen = 0
                for name in CLASS_NAMES:
                    value = (row.get(name) or "").strip().lower()
                    if value in {"1", "true", "yes"}:
                        totals[split]["positive"][name] += 1
                        labels_seen += 1
                    elif value in {"0", "false", "no"}:
                        totals[split]["negative"][name] += 1
                        labels_seen += 1
                    elif value in UNKNOWN:
                        totals[split]["unknown"][name] += 1
                    else:
                        issues.append(f"{split}.csv:{row_no}: invalid value {row.get(name)!r} for {name}.")
                if labels_seen == 0:
                    issues.append(f"{split}.csv:{row_no}: no known reviewed labels.")
                totals[split]["images"] += 1

    for split in SPLITS:
        totals[split]["groups"] = len(group_sets[split])
    insufficient = {name: {split: totals[split]["positive"][name] for split in SPLITS}
                    for name in CLASS_NAMES
                    if any(totals[split]["positive"][name] < min_per_class for split in SPLITS)}
    if insufficient:
        issues.append(f"fewer than {min_per_class} known positive labels per class in each split: {insufficient}")
    if any(totals[s]["images"] == 0 for s in SPLITS):
        issues.append("one or more train/validation/test manifests contain no usable image rows.")

    return {"data_dir": str(data_dir), "passed": not issues, "ready_for_training": not issues,
            "min_positive_per_class_per_split": min_per_class, "source_count": len(sources),
            "commercial_rights": commercial_rights,
            "split_counts": totals, "image_checks": image_status, "missing_files": missing_files,
            "corrupt_files": corrupt_files, "insufficient_classes": insufficient, "issues": issues}


def write_empty_manifests(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "source_url", "license_id", "attribution", *RIGHTS_COLUMNS])
        writer.writerow(["indian_footpath_zenodo", "https://zenodo.org/records/17154852", "CC BY 4.0",
                         "Chakurkar et al. (2025), Indian Footpath Damage Segmentation Dataset, DOI:10.5281/zenodo.17154852; changes: SafeWalk label mapping.",
                         "CC BY 4.0 (record; scope pending confirmation)", "CC BY 4.0 (record; scope pending confirmation)",
                         "pending_license_scope_review", "uncertain_pending_written_confirmation", "yes_subject_to_rights_scope",
                         "pending_written_confirmation", "pending_legal_review", "Attribution; indicate changes; paper says academic/research use; confirm image/annotation scope and model rights",
                         "https://zenodo.org/records/17154852", "yes"])
    for split in SPLITS:
        path = data_dir / f"{split}.csv"
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(MANIFEST_COLUMNS)


def write_report(report: dict, data_dir: Path) -> None:
    (data_dir / "DATASET_AUDIT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# SafeWalk infrastructure dataset audit", "", f"**Audit passed:** {report['passed']}",
             f"**Training ready:** {report['ready_for_training']}", "",
             "Unknown labels are counted separately and never converted to negatives.", "",
             "Commercial-use gate: each registered source needs separate image and annotation license evidence. A non-cleared status or outstanding legal review blocks training readiness.", "",
             "## Commercial rights register", "",
             "| Source | Image license | Annotation license | Status | Commercial use | Modification/annotation | ML training | Deployment | Weight redistribution | Legal review |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rights in report.get("commercial_rights", []):
        lines.append("| {source_id} | {image_license_id} | {annotation_license_id} | {commercial_status} | {commercial_use} | {modification_annotation} | {ml_training} | {commercial_deployment} | {weight_redistribution} | {legal_review_required} |".format(**rights))
    lines += ["", "Commercial status is a rights-screening gate, not a legal guarantee. Check obligations and evidence URLs in `sources.csv` and `DATASETS.md`.", "",
             "| Split | Images | Groups | Class | Positive | Negative | Unknown |", "|---|---:|---:|---|---:|---:|---:|"]
    for split, summary in report["split_counts"].items():
        for name in CLASS_NAMES:
            lines.append(f"| {split} | {summary['images']} | {summary['groups']} | {name} | {summary['positive'][name]} | {summary['negative'][name]} | {summary['unknown'][name]} |")
    lines += ["", f"Missing files: {report['image_checks']['missing']}", f"Corrupt images: {report['image_checks']['corrupt']}",
              f"Duplicate image rows: {report['image_checks']['exact_duplicate']}",
              f"Perceptual-hash close pairs (includes same-split repeats): {report['image_checks']['near_duplicate']}; cross-split candidates reviewed as distinct: {report['image_checks']['near_duplicate_reviewed_distinct']}",
              "", "## Remaining issues", ""]
    lines.extend(f"- {issue}" for issue in report["issues"])
    (data_dir / "DATASET_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="deep_learning/data")
    parser.add_argument("--min-per-class", type=int, default=10)
    parser.add_argument("--initialize-empty-manifests", action="store_true")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    if args.initialize_empty_manifests:
        write_empty_manifests(data_dir)
    report = audit(data_dir, args.min_per_class)
    write_report(report, data_dir)
    print(json.dumps({"passed": report["passed"], "ready_for_training": report["ready_for_training"],
                      "issues": report["issues"], "report": str(data_dir / "DATASET_AUDIT.md")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
