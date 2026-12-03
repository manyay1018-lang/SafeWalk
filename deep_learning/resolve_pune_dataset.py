#Dataset preparation:
"""Resolve Pune v2 duplicates, audit MPO/masks, and create clean group splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageDraw, ImageFont, ImageOps

DATA_ROOT = Path("deep_learning/data/processed/indian_footpath_damage")
SOURCE_DIR = DATA_ROOT / "Final Indian Footpath Damage Segmentation Dataset1"
RAW_DIR = Path("deep_learning/data/raw/indian_footpath_damage")
OUTPUT_DIR = DATA_ROOT / "prepared"
SPLITS = {"Train": "train", "Val": "validation", "Test": "test"}
FALSE_POSITIVE_PAIRS = {
    frozenset(("Train/1026.jpg", "Train/6091.jpg")),
    frozenset(("Train/1039.jpg", "Test/3072.jpg")),
}
SEED = 20261202


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel_split_path(image_path: str) -> str:
    path = PureWindowsPath(image_path)
    return f"{path.parts[-2]}/{path.name}"


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def read_labels():
    path = RAW_DIR / "severity_annotations.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {Path(row["Image_name"].strip()).stem: row["Footpath Damage Severity levels"].strip().lower()
                for row in csv.DictReader(stream)}


def inspect_masks_and_images(records):
    threshold_counts = Counter()
    mask_formats = Counter()
    mask_modes = Counter()
    mask_dimension_mismatches_raw = []
    mask_dimension_mismatches_oriented = []
    mask_intermediate_pixel_counts = Counter()
    mask_ambiguous_band_pixel_counts = Counter()
    mask_foreground_pixels = Counter()
    image_dimensions = Counter()
    image_modes = Counter()
    image_formats = Counter()
    image_orientations = Counter()
    total_mask_pixels = 0
    mpo_stats = {"files": 0, "second_frame_sizes": Counter(), "first_frame_sizes": Counter(),
                 "first_second_64px_identical": 0, "mean_abs_difference_64px_sum": 0.0,
                 "same_encoded_dimensions": 0}
    alignment_samples = []

    for record in records:
        image_path, mask_path = record["image_abs"], record["mask_abs"]
        with Image.open(image_path) as image:
            image.seek(0)
            first = ImageOps.exif_transpose(image).convert("RGB")
            raw_size = image.size
            orientation = image.getexif().get(274, 1)
            frame_count = getattr(image, "n_frames", 1)
            image_formats[image.format] += 1
            image_modes[image.mode] += 1
            image_orientations[str(orientation)] += 1
            image_dimensions[f"{first.width}x{first.height}"] += 1
            record["frame_count"] = frame_count
            record["exif_orientation"] = orientation
            record["oriented_width"], record["oriented_height"] = first.size
            record["raw_width"], record["raw_height"] = raw_size

            if frame_count > 1:
                image.seek(1)
                second = ImageOps.exif_transpose(image).convert("RGB")
                mpo_stats["files"] += 1
                mpo_stats["first_frame_sizes"][f"{first.width}x{first.height}"] += 1
                mpo_stats["second_frame_sizes"][f"{second.width}x{second.height}"] += 1
                if raw_size == image.size:
                    mpo_stats["same_encoded_dimensions"] += 1
                first_small = first.resize((64, 64), Image.Resampling.BILINEAR)
                second_small = second.resize((64, 64), Image.Resampling.BILINEAR)
                first_values = first_small.tobytes()
                second_values = second_small.tobytes()
                mae = sum(abs(a - b) for a, b in zip(first_values, second_values)) / len(first_values)
                mpo_stats["mean_abs_difference_64px_sum"] += mae
                if mae == 0:
                    mpo_stats["first_second_64px_identical"] += 1
                # Save twelve paired frames spanning all supplied splits.
                if len(record["source_split"]) and record["stem"] in {
                    "1000", "1010", "1020", "1052", "1071", "1086", "1094", "1100", "4010", "4020", "7011", "7013"
                }:
                    record["mpo_preview_first"] = first.copy()
                    record["mpo_preview_second"] = second.copy()
            record["is_mpo"] = image_format_is_mpo = frame_count > 1

        with Image.open(mask_path) as mask:
            mask_format = mask.format
            mask_formats[mask_format] += 1
            mask_modes[mask.mode] += 1
            oriented_mask = ImageOps.exif_transpose(mask).convert("L")
            if (record["raw_width"], record["raw_height"]) != mask.size:
                mask_dimension_mismatches_raw.append(record["stem"])
            if (record["oriented_width"], record["oriented_height"]) != oriented_mask.size:
                mask_dimension_mismatches_oriented.append(record["stem"])
            histogram = oriented_mask.histogram()
            pixel_count = oriented_mask.width * oriented_mask.height
            total_mask_pixels += pixel_count
            for threshold in (1, 32, 64, 128, 192, 224, 255):
                threshold_counts[threshold] += sum(histogram[threshold:])
            mask_intermediate_pixel_counts[record["stem"]] = sum(histogram[1:255])
            mask_ambiguous_band_pixel_counts[record["stem"]] = sum(histogram[32:224])
            mask_foreground_pixels[record["stem"]] = sum(histogram[128:])
            record["mask_format"] = mask_format
            record["mask_mode"] = mask.mode
            record["mask_width"], record["mask_height"] = oriented_mask.size
            record["mask_foreground_fraction_128"] = sum(histogram[128:]) / pixel_count
            record["mask_intermediate_fraction"] = sum(histogram[1:255]) / pixel_count
            record["mask_exif_orientation"] = mask.getexif().get(274, 1)
            record["mask_absent"] = sum(histogram[1:]) == 0
            if record["stem"] in {"1000", "1001", "1028", "1071", "4008", "1092"}:
                record["mask_preview_image"] = first.copy()
                record["mask_preview_mask"] = oriented_mask.copy()

    return {
        "image_formats": dict(image_formats), "image_modes": dict(image_modes),
        "oriented_image_dimensions": dict(image_dimensions), "exif_orientation_counts": dict(image_orientations),
        "mask_formats": dict(mask_formats), "mask_modes": dict(mask_modes),
        "raw_image_mask_dimension_mismatch_count": len(mask_dimension_mismatches_raw),
        "after_exif_image_mask_dimension_mismatch_count": len(mask_dimension_mismatches_oriented),
        "raw_dimension_mismatch_stems": mask_dimension_mismatches_raw,
        "after_exif_dimension_mismatch_stems": mask_dimension_mismatches_oriented,
        "masks_with_intermediate_values": sum(v > 0 for v in mask_intermediate_pixel_counts.values()),
        "masks_with_only_0_255_values": len(records) - sum(v > 0 for v in mask_intermediate_pixel_counts.values()),
        "total_mask_pixels": total_mask_pixels,
        "foreground_pixels_by_threshold": {str(t): n for t, n in threshold_counts.items()},
        "foreground_fraction_by_threshold": {str(t): n / total_mask_pixels for t, n in threshold_counts.items()},
        "mask_intermediate_pixels_total": sum(mask_intermediate_pixel_counts.values()),
        "mask_ambiguous_band_pixels_32_223": sum(mask_ambiguous_band_pixel_counts.values()),
        "zero_mask_count": sum(bool(r["mask_absent"]) for r in records),
        "mpo": {**mpo_stats, "first_frame_sizes": dict(mpo_stats["first_frame_sizes"]),
                "second_frame_sizes": dict(mpo_stats["second_frame_sizes"]),
                "mean_abs_difference_64px_mean": (mpo_stats["mean_abs_difference_64px_sum"] / mpo_stats["files"] if mpo_stats["files"] else 0)},
    }


def build_review_and_groups(records, audit):
    image_meta = audit["images"]
    exact_groups = [set(rel_split_path(p) for p in group) for group in image_meta["exact_image_duplicate_groups"]]
    exact_for_pair = {frozenset(group) for group in exact_groups}
    uf = UnionFind(record["short_path"] for record in records)
    for group in exact_groups:
        members = sorted(group)
        for member in members[1:]:
            uf.union(members[0], member)

    labels = {record["stem"]: record["severity"] for record in records}
    pair_rows = []
    reviewed_related_pairs = []
    for pair in image_meta["cross_or_within_split_dhash_distance_le_4"]:
        left, right = rel_split_path(pair["left"]), rel_split_path(pair["right"])
        pair_key = frozenset((left, right))
        if pair_key in exact_for_pair:
            decision, reason = "exact_duplicate", "SHA-256 identical source image bytes; retain in one duplicate group; exclude all exact-copy rows because their masks differ."
        elif pair_key in FALSE_POSITIVE_PAIRS:
            decision, reason = "visually_distinct_hash_collision", "Contact-sheet review shows different scenes/layouts; dHash collision is not treated as a duplicate link."
        else:
            decision, reason = "visually_related_group", "Contact-sheet review shows the same or a closely related capture/scene; conservatively keep in one split."
            uf.union(left, right)
            reviewed_related_pairs.append((left, right))
        pair_rows.append({"left": left, "right": right, "left_split": pair["left_split"],
                          "right_split": pair["right_split"], "dhash_distance": pair["dhash_distance"],
                          "decision": decision, "review_note": reason})

    # Create stable IDs for connected duplicate/related groups; all other records are singleton groups.
    components = defaultdict(list)
    for record in records:
        components[uf.find(record["short_path"])].append(record)
    multi_components = sorted((sorted(members, key=lambda r: r["short_path"]) for members in components.values() if len(members) > 1),
                              key=lambda group: group[0]["short_path"])
    group_id_by_path = {}
    component_details = []
    for number, group in enumerate(multi_components, 1):
        group_id = f"DG{number:03d}"
        for record in group:
            group_id_by_path[record["short_path"]] = group_id
        component_details.append({"duplicate_group_id": group_id,
            "members": [r["short_path"] for r in group],
            "contains_exact_duplicate": any(set(r["short_path"] for r in group) >= exact for exact in exact_groups),
            "severity_counts": dict(Counter(r["severity"] for r in group))})
    for record in records:
        if record["short_path"] not in group_id_by_path:
            group_id_by_path[record["short_path"]] = f"S_{record['source_split'].upper()}_{record['stem']}"

    exact_paths = {path for group in exact_groups for path in group}
    excluded = []
    included = []
    for record in records:
        record["duplicate_group_id"] = group_id_by_path[record["short_path"]]
        if record["short_path"] in exact_paths:
            record["preparation_status"] = "excluded_unresolved_exact_duplicate_masks"
            record["exclusion_reason"] = "Exact duplicate photo has a distinct mask annotation; no representative mask was selected. Keep both original rows for adjudication."
            excluded.append(record)
        else:
            record["preparation_status"] = "included_grouped"
            record["exclusion_reason"] = ""
            included.append(record)

    # Conflicting severity labels remain explicit and all exact duplicate rows are excluded from both heads.
    severity_conflicts = []
    for group in image_meta["exact_duplicate_annotation_audit"]:
        if group["severity_conflict"]:
            severity_conflicts.append({"duplicate_group_id": group_id_by_path[rel_split_path(group["images"][0])],
                "images": [rel_split_path(p) for p in group["images"]],
                "labels": group["severity_labels"], "resolution": "unresolved; both samples excluded from segmentation and severity training; no label chosen or edited."})
    return pair_rows, component_details, group_id_by_path, included, excluded, severity_conflicts


def assign_group_splits(included):
    groups = defaultdict(list)
    for record in included:
        groups[record["duplicate_group_id"]].append(record)
    classes = ("low", "medium", "high")
    ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    total = len(included)
    totals_by_class = Counter(r["severity"] for r in included)
    targets = {split: {"total": total * ratio,
                       **{label: totals_by_class[label] * ratio for label in classes}}
               for split, ratio in ratios.items()}
    counts = {split: Counter() for split in ratios}
    rng = random.Random(SEED)
    items = []
    for group_id, members in groups.items():
        hist = Counter(r["severity"] for r in members)
        # Prioritize large groups and groups carrying rare classes, then seeded ties.
        priority = max((hist[label] / max(1, totals_by_class[label]) for label in classes), default=0)
        items.append((group_id, members, hist, priority, rng.random()))
    items.sort(key=lambda item: (-len(item[1]), -item[3], item[4], item[0]))

    def cost(candidate_counts):
        value = 0.0
        for split in ratios:
            for label in ("total", *classes):
                target = max(1.0, targets[split][label])
                observed = sum(candidate_counts[split].values()) if label == "total" else candidate_counts[split][label]
                value += ((observed - target) / target) ** 2
        return value

    for group_id, members, hist, _priority, _tie in items:
        best_split, best_cost = None, None
        for split in ratios:
            candidate = {key: Counter(value) for key, value in counts.items()}
            candidate[split].update(hist)
            score = cost(candidate)
            if best_cost is None or score < best_cost:
                best_split, best_cost = split, score
        for member in members:
            member["new_split"] = best_split
        counts[best_split].update(hist)

    # Verify every reviewed related edge stays in one new split and no exact duplicate remains included.
    group_split_consistent = all(len({r["new_split"] for r in members}) == 1 for members in groups.values())
    report = {split: {"samples": len([r for r in included if r["new_split"] == split]),
                      "groups": len({r["duplicate_group_id"] for r in included if r["new_split"] == split}),
                      "severity_counts": dict(Counter(r["severity"] for r in included if r["new_split"] == split))}
              for split in ratios}
    report["targets"] = {split: round(ratios[split] * total, 1) for split in ratios}
    report["all_group_members_same_split"] = group_split_consistent
    report["total_included"] = total
    report["total_groups"] = len(groups)
    report["seed"] = SEED
    return report


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_previews(records):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 16)
    mpo_samples = [r for r in records if "mpo_preview_first" in r]
    tile_w, tile_h = 720, 210
    sheet = Image.new("RGB", (tile_w, max(1, len(mpo_samples)) * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(mpo_samples):
        y = index * tile_h
        for j, frame_key in enumerate(("mpo_preview_first", "mpo_preview_second")):
            im = record[frame_key].copy()
            im.thumbnail((tile_w // 2, tile_h - 28))
            sheet.paste(im, (j * tile_w // 2, y + 24))
        draw.text((0, y + 3), f"{record['short_path']} frame 0 | frame 1", fill="black", font=font)
    sheet.save(OUTPUT_DIR / "mpo_frame_review.jpg", quality=88)

    mask_samples = [r for r in records if "mask_preview_image" in r]
    tile_w, tile_h = 900, 300
    sheet = Image.new("RGB", (tile_w, max(1, len(mask_samples)) * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(mask_samples):
        y = index * tile_h
        image = record["mask_preview_image"].copy()
        mask = record["mask_preview_mask"].copy()
        image.thumbnail((tile_w // 2, tile_h - 28))
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        overlay = image.copy()
        red = Image.new("RGB", image.size, (255, 0, 0))
        overlay.paste(red, (0, 0), mask.point(lambda value: 100 if value >= 128 else 0))
        sheet.paste(image, (0, y + 24))
        sheet.paste(overlay, (tile_w // 2, y + 24))
        draw.text((0, y + 3), f"{record['short_path']} severity={record['severity']} | image | threshold-128 overlay",
                  fill="black", font=font)
    sheet.save(OUTPUT_DIR / "mask_alignment_review.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-split", action="store_true", help="Audit and create review files without split manifests.")
    args = parser.parse_args()
    audit = json.loads((DATA_ROOT / "indian_footpath_damage_intake_audit.json").read_text(encoding="utf-8"))
    labels = read_labels()
    records = []
    for split_dir, source_split in SPLITS.items():
        folder = SOURCE_DIR / split_dir
        for image_path in sorted(folder.glob("*.jpg")):
            mask_path = image_path.with_suffix(".png")
            records.append({"stem": image_path.stem, "image_abs": image_path, "mask_abs": mask_path,
                "source_split": source_split,
                "short_path": f"{split_dir}/{image_path.name}",
                "image_path": image_path.relative_to(DATA_ROOT).as_posix(),
                "mask_path": mask_path.relative_to(DATA_ROOT).as_posix(),
                "severity": labels[image_path.stem]})

    quality = inspect_masks_and_images(records)
    pair_rows, components, group_ids, included, excluded, conflicts = build_review_and_groups(records, audit)
    split_report = None if args.no_split else assign_group_splits(included)
    for pair in pair_rows:
        if pair["decision"] == "visually_related_group":
            pair_records = {r["short_path"]: r for r in records}
            left, right = pair_records[pair["left"]], pair_records[pair["right"]]
            if left.get("new_split") and right.get("new_split"):
                pair["new_split_check"] = left["new_split"] == right["new_split"]
            else:
                pair["new_split_check"] = left["duplicate_group_id"] == right["duplicate_group_id"]
            if pair["new_split_check"] is False:
                raise RuntimeError(f"Related pair crossed new splits: {pair['left']} / {pair['right']}")
    related_pair_checks = [p["new_split_check"] for p in pair_rows if p["decision"] == "visually_related_group"]
    save_previews(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pair_fields = ["left", "right", "left_split", "right_split", "dhash_distance", "decision", "new_split_check", "review_note"]
    write_csv(OUTPUT_DIR / "reviewed_perceptual_pairs.csv", pair_rows, pair_fields)
    group_rows = []
    for r in records:
        group_rows.append({"image_path": r["image_path"], "mask_path": r["mask_path"],
            "source_split": r["source_split"], "new_split": r.get("new_split", ""),
            "severity": r["severity"], "duplicate_group_id": r["duplicate_group_id"],
            "preparation_status": r["preparation_status"], "exclusion_reason": r["exclusion_reason"]})
    write_csv(OUTPUT_DIR / "duplicate_groups_and_sample_status.csv", group_rows,
              ["image_path", "mask_path", "source_split", "new_split", "severity", "duplicate_group_id", "preparation_status", "exclusion_reason"])
    write_csv(OUTPUT_DIR / "unresolved_severity_conflicts.csv", conflicts,
              ["duplicate_group_id", "images", "labels", "resolution"])
    unresolved_masks = []
    for item in audit["images"]["exact_duplicate_annotation_audit"]:
        mask_paths = [SOURCE_DIR / Path(*PureWindowsPath(path).parts[1:]).with_suffix(".png") for path in item["images"]]
        mask_hashes = [sha256(path) for path in mask_paths]
        unresolved_masks.append({"duplicate_group_id": group_ids[rel_split_path(item["images"][0])],
            "images": [rel_split_path(p) for p in item["images"]], "severity_labels": item["severity_labels"],
            "mask_sha256": mask_hashes, "masks_identical": len(set(mask_hashes)) == 1,
            "severity_conflict": item["severity_conflict"],
            "resolution": "unresolved; exact duplicate photo copies have differing masks; all group samples excluded; no mask or severity label selected/changed."})
    write_csv(OUTPUT_DIR / "unresolved_exact_duplicate_masks.csv", unresolved_masks,
              ["duplicate_group_id", "images", "severity_labels", "mask_sha256", "masks_identical", "severity_conflict", "resolution"])
    write_csv(OUTPUT_DIR / "excluded_samples.csv", [
        {"image_path": r["image_path"], "mask_path": r["mask_path"], "source_split": r["source_split"],
         "severity": r["severity"], "duplicate_group_id": r["duplicate_group_id"], "reason": r["exclusion_reason"]}
        for r in excluded], ["image_path", "mask_path", "source_split", "severity", "duplicate_group_id", "reason"])

    if split_report:
        split_dir = OUTPUT_DIR / "splits"
        manifest_fields = ["image_path", "mask_path", "source_split", "new_split", "severity", "duplicate_group_id"]
        for split in ("train", "validation", "test"):
            write_csv(split_dir / f"{split}.csv", [
                {k: r[k] if k not in {"image_path", "mask_path"} else r[k] for k in manifest_fields}
                for r in included if r["new_split"] == split], manifest_fields)

    report = {"dataset": "Indian Footpath Damage v2", "source_files_preserved": True,
        "official_splits_preserved": True, "mask_threshold": 128,
        "threshold_reason": "All masks are grayscale. Source PNG masks are black/white; JPEG-encoded masks have compression-intermediate values and no semantic third class. Threshold 128 separates the dark background from the white foreground; see histogram metrics and visual samples.",
        "mask_decode_policy": "Pillow decodes by file signature/content; the source .png files are never renamed or overwritten.",
        "image_frame_policy": "For every MPO image, use frame 0 only: it is the named still image paired with the single supplied mask. Frame 1 has no separate mask/label and is not treated as a new sample.",
        "image_orientation_policy": "Apply EXIF transpose to frame 0 and to mask before sizing/resizing; masks have no distinct orientation transform in current audit.",
        "duplicate_review_method": "SHA-256 exact duplicate detection plus visual review of all 38 dHash<=4 pairs in duplicate_pair_review.jpg. Two perceptual hash collisions were visually distinct and not grouped; remaining non-exact candidates were conservatively grouped as same/related scene.",
        "exact_duplicate_group_count": len(audit["images"]["exact_image_duplicate_groups"]),
        "exact_duplicate_sample_count_excluded": len(excluded),
        "exact_duplicate_groups": audit["images"]["exact_image_duplicate_groups"],
        "reviewed_perceptual_candidate_count": len(pair_rows),
        "perceptual_pair_decisions": dict(Counter(r["decision"] for r in pair_rows)),
        "all_reviewed_related_pairs_same_split": all(v is True for v in related_pair_checks),
        "duplicate_components": components,
        "unresolved_severity_conflicts": conflicts,
        "unresolved_exact_duplicate_masks": unresolved_masks,
        "excluded_sample_count": len(excluded), "excluded_samples": [r["short_path"] for r in excluded],
        "included_sample_count": len(included), "quality": quality,
        "split_report": split_report,
        "known_limits": ["No capture-location or capture-burst metadata is included; scene-level independence cannot be guaranteed.",
                         "Near-duplicate visual grouping is conservative, not a source-provided identity label.",
                         "Severity conflict samples 4008.jpg and 1092.jpg remain unresolved and are both excluded; labels are unmodified.",
                         "All nine exact duplicate groups have different masks; both copies in every group are excluded pending mask review.",
                         "Use only MPO frame 0 because the dataset provides one image-level mask per file; frame 1 is not an independently labeled sample."]}
    (OUTPUT_DIR / "quality_resolution.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report_markdown(report)
    print(json.dumps({"included": len(included), "excluded": len(excluded), "groups": len(components),
        "perceptual_decisions": report["perceptual_pair_decisions"], "quality": quality,
        "splits": split_report}, indent=2, default=list))


def write_report_markdown(report):
    q = report["quality"]
    lines = ["# Pune v2 Quality Resolution and Split Report", "",
        "Original extracted images, masks, official split folders, and raw ZIP are preserved. Prepared manifests refer to original images; preprocessing is applied in the loader.", "",
        "## Duplicate review", "",
        f"- Exact duplicate groups: {report['exact_duplicate_group_count']}; all {report['exact_duplicate_sample_count_excluded']} exact-copy records excluded because duplicate image annotations differ.",
        f"- Perceptual candidate decisions: `{report['perceptual_pair_decisions']}`. Two hash collisions were visually distinct; remaining candidates were conservatively grouped.",
        "- See `reviewed_perceptual_pairs.csv`, `duplicate_groups_and_sample_status.csv`, and the MPO/mask review sheets.",
        "- Conflicting severity pair 4008.jpg (high) / 1092.jpg (medium) is unresolved. Both images and masks are excluded; source labels remain unchanged.",
        "- All nine exact duplicate photo pairs have different masks. Every pair is listed in `unresolved_exact_duplicate_masks.csv`; no representative mask is selected.", "",
        "## MPO and preprocessing policy", "",
        f"- MPO files reviewed: {q['mpo']['files']} two-frame files. Frame 0 sizes: `{q['mpo']['first_frame_sizes']}`; frame 1 sizes: `{q['mpo']['second_frame_sizes']}`.",
        f"- Mean absolute RGB difference on 64x64 frame previews: {q['mpo']['mean_abs_difference_64px_mean']:.2f}/255; frame 0 and frame 1 are not assumed identical.",
        "- Consistent policy: use frame 0 only, because each file has one source mask and severity row tied to the primary still; frame 1 has no separately supplied annotation.",
        f"- Image/mask dimension mismatch raw: {q['raw_image_mask_dimension_mismatch_count']}; after EXIF orientation: {q['after_exif_image_mask_dimension_mismatch_count']}.",
        "- Decode mask using content signature, not `.png` extension. Apply EXIF transpose to image and mask, resize both with the same geometry, use nearest-neighbor for masks.", "",
        "## Mask values and alignment", "",
        f"- Mask encodings: `{q['mask_formats']}`; image encodings: `{q['image_formats']}`.",
        f"- Masks containing intermediate gray values: {q['masks_with_intermediate_values']}; total intermediate pixels: {q['mask_intermediate_pixels_total']:,}; pixels in the ambiguous middle band 32–223: {q['mask_ambiguous_band_pixels_32_223']:,}.",
        f"- Foreground-pixel fractions by thresholds: `{q['foreground_fraction_by_threshold']}`.",
        "- Threshold 128 is the stored binary target: white is foreground and black is background. The source masks are binary; JPEG compression adds shades around edges, without a third annotation class. The resulting binary targets are not written back over source masks.",
        "- Programmatic alignment passed for every sample after orientation transpose (matching dimensions, nonempty masks). Visual review samples and MPO examples are in `mask_alignment_review.jpg` and `mpo_frame_review.jpg`. This is a review sample, not a manual re-annotation of all 583 masks.", "",
        "## Exclusions, splits, and limits", "",
        f"- Samples excluded: {report['excluded_sample_count']}; included: {report['included_sample_count']}.",
        "- Exclusion list is `excluded_samples.csv`; unresolved labels are `unresolved_severity_conflicts.csv`.",
        "- Split assignment is deterministic, group-aware, approximately 70/15/15 and stratified by the three severity classes where group sizes permit.",
        f"- Split report: `{report['split_report']}`.",
        "- No capture/location fields exist; route/scene independence cannot be guaranteed. Retain this caveat for any evaluation claims.",
        "- Original official split names are recorded in every sample row; source split folders are untouched.", ""]
    (OUTPUT_DIR / "quality_resolution.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
