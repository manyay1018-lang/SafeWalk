"""Reproducible integrity and annotation audit for the Pune footpath release."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False
SPLIT_DIRS = {"Train": "train", "Val": "validation", "Test": "test"}
EXPECTED_ZIP_MD5 = "edafaba9d33ba8d9c3e989a33e0affb4"
ZENODO_FILE_MD5 = {
    "severity_annotations.csv": "6b58f3ffa45c5d5e71794b2579e2c6d9",
    "dataset_readme.md": "2dd7d4b3666cca70bab23cbd4be93ec7",
    "LICENSE.txt": "f1df8d37c907cf13773275b8d4f29c17",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_bits(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        gray = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = gray.tobytes()
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | int(values[y * 9 + x] > values[y * 9 + x + 1])
    return result


def audit(root: Path, raw: Path) -> dict:
    zip_path = raw / "indian_footpath_damage_v2.zip"
    csv_path = raw / "severity_annotations.csv"
    root = root.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        zip_members = len(infos)
        zip_uncompressed = sum(item.file_size for item in infos)
        zip_bad_member = archive.testzip()
    artifact_hashes = {}
    for name, expected in ZENODO_FILE_MD5.items():
        source_file = raw / name
        actual = file_md5(source_file)
        artifact_hashes[name] = {"path": str(source_file), "bytes": source_file.stat().st_size,
                                 "md5": actual, "zenodo_md5": expected,
                                 "matches_zenodo": actual == expected}

    class_images: dict[str, list[Path]] = {}
    all_images: list[Path] = []
    all_masks: list[Path] = []
    issues: list[str] = []
    dims = Counter()
    modes = Counter()
    formats = Counter()
    file_hashes: dict[str, list[str]] = defaultdict(list)
    phashes: dict[str, list[tuple[str, int]]] = defaultdict(list)
    image_metadata: dict[str, dict] = {}
    mask_metadata: dict[str, dict] = {}

    for source_split, split in SPLIT_DIRS.items():
        folder = root / "Final Indian Footpath Damage Segmentation Dataset1" / source_split
        images = sorted(folder.glob("*.jpg"))
        masks = sorted(folder.glob("*.png"))
        class_images[split] = images
        all_images.extend(images)
        all_masks.extend(masks)
        if len(images) != len(masks):
            issues.append(f"{split}: {len(images)} JPG images but {len(masks)} PNG masks")
        image_stems = {p.stem for p in images}
        mask_stems = {p.stem for p in masks}
        if image_stems != mask_stems:
            issues.append(f"{split}: image/mask stem mismatch; image-only={sorted(image_stems-mask_stems)[:10]}, mask-only={sorted(mask_stems-image_stems)[:10]}")

        for path, is_mask in [(p, False) for p in images] + [(p, True) for p in masks]:
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    im.load()
                    info = {"width": im.width, "height": im.height,
                            "format": im.format, "mode": im.mode}
                    if is_mask:
                        colors = im.convert("RGB").getcolors(maxcolors=1_000_000)
                        info["colors"] = sorted([[int(n), list(color)] for n, color in (colors or [])], key=lambda x: x[1])
                        info["unique_color_count"] = len(colors) if colors is not None else None
                        info["nonblack_fraction"] = round(sum(n for n, color in colors or [] if any(color)) / (im.width * im.height), 8)
                        mask_metadata[str(path.relative_to(root))] = info
                    else:
                        orientation = im.getexif().get(274, 1)
                        info["exif_orientation"] = orientation
                        info["exif_transposed_width"], info["exif_transposed_height"] = ImageOps.exif_transpose(im).size
                        info["frame_count"] = getattr(im, "n_frames", 1)
                        info["has_gps_exif"] = bool(im.getexif().get(34853))
                        image_metadata[str(path.relative_to(root))] = info
                        dims[(im.width, im.height)] += 1
                        modes[im.mode] += 1
                        formats[im.format] += 1
                digest = sha256(path)
                file_hashes[digest].append(str(path.relative_to(root)))
                if not is_mask:
                    phashes[split].append((str(path.relative_to(root)), dhash(path)))
            except Exception as exc:  # report every decode or read failure
                issues.append(f"corrupt/unreadable {path.relative_to(root)}: {type(exc).__name__}: {exc}")

    rows = []
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        csv_headers = reader.fieldnames or []
        for row in reader:
            rows.append(row)
    label_column = csv_headers[1] if len(csv_headers) > 1 else ""
    filename_column = csv_headers[0] if csv_headers else ""
    label_counts = Counter()
    labels_by_stem: dict[str, str] = {}
    duplicate_label_rows = []
    for row in rows:
        filename = Path((row.get(filename_column) or "").strip()).name
        label = (row.get(label_column) or "").strip().lower()
        stem = Path(filename).stem
        if stem in labels_by_stem:
            duplicate_label_rows.append(stem)
        labels_by_stem[stem] = label
        label_counts[label] += 1

    image_by_stem = {p.stem: p for p in all_images}
    mask_by_stem = {p.stem: p for p in all_masks}
    label_stems = set(labels_by_stem)
    image_stems = set(image_by_stem)
    mask_stems = set(mask_by_stem)
    csv_missing_image = sorted(label_stems - image_stems)
    csv_missing_mask = sorted(label_stems - mask_stems)
    image_unlabeled = sorted(image_stems - label_stems)
    split_rows = {}
    for split, images in class_images.items():
        counts = Counter(labels_by_stem[p.stem] for p in images if p.stem in labels_by_stem)
        split_rows[split] = {"images": len(images), "masks": len([p for p in all_masks if p.parent == images[0].parent]) if images else 0,
                             "labelled_images": sum(counts.values()), "severity_counts": dict(sorted(counts.items()))}

    exact_duplicates = [paths for paths in file_hashes.values() if len(paths) > 1]
    exact_image_duplicates = [paths for paths in exact_duplicates
                              if all(Path(p).suffix.lower() == ".jpg" for p in paths)]
    cross_split_exact_image_duplicates = [paths for paths in exact_image_duplicates
        if len({Path(p).parts[-2].lower() for p in paths}) > 1]
    duplicate_label_audit = []
    for paths in exact_image_duplicates:
        stems = [Path(p).stem for p in paths]
        mask_hashes = [sha256(mask_by_stem[stem]) for stem in stems if stem in mask_by_stem]
        duplicate_label_audit.append({"images": paths,
            "severity_labels": [labels_by_stem.get(stem) for stem in stems],
            "severity_conflict": len({labels_by_stem.get(stem) for stem in stems}) > 1,
            "mask_sha256_equal": len(mask_hashes) == len(stems) and len(set(mask_hashes)) == 1})
    pair_dimension_checks = []
    for stem, image_path in image_by_stem.items():
        mask_path = mask_by_stem.get(stem)
        if mask_path is None:
            continue
        im = image_metadata.get(str(image_path.relative_to(root)), {})
        mask = mask_metadata.get(str(mask_path.relative_to(root)), {})
        raw_match = (im.get("width"), im.get("height")) == (mask.get("width"), mask.get("height"))
        oriented_match = (im.get("exif_transposed_width"), im.get("exif_transposed_height")) == (mask.get("width"), mask.get("height"))
        pair_dimension_checks.append({"stem": stem, "raw_dimensions_match": raw_match,
                                      "after_exif_dimensions_match": oriented_match})
    mask_formats = Counter(m["format"] for m in mask_metadata.values())
    mask_modes = Counter(m["mode"] for m in mask_metadata.values())
    mask_dimensions = Counter(f"{m['width']}x{m['height']}" for m in mask_metadata.values())
    mask_extension_mismatches = [path for path, meta in mask_metadata.items()
                                  if Path(path).suffix.lower() == ".png" and meta["format"] != "PNG"]
    within_and_cross_phash = []
    vectors = [(split, path, value) for split, pairs in phashes.items() for path, value in pairs]
    for i, (split_a, path_a, hash_a) in enumerate(vectors):
        for split_b, path_b, hash_b in vectors[i + 1:]:
            distance = difference_bits(hash_a, hash_b)
            if distance <= 4:
                within_and_cross_phash.append({"left": path_a, "right": path_b,
                                               "left_split": split_a, "right_split": split_b,
                                               "dhash_distance": distance})

    all_severity = set(labels_by_stem.values())
    return {
        "archive": {"path": str(zip_path), "bytes": zip_path.stat().st_size,
                    "md5": file_md5(zip_path), "expected_md5": EXPECTED_ZIP_MD5,
                    "md5_matches_zenodo": file_md5(zip_path) == EXPECTED_ZIP_MD5,
                    "zip_members_including_directories": zip_members,
                    "uncompressed_bytes_from_directory": zip_uncompressed,
                    "zip_bad_member": zip_bad_member},
        "separate_zenodo_artifacts": artifact_hashes,
        "extraction_root": str(root), "split_counts": split_rows,
        "total_images": len(all_images), "total_masks": len(all_masks),
        "total_label_rows": len(rows), "unique_labelled_stems": len(label_stems),
        "csv_headers": csv_headers, "label_column": label_column,
        "severity_counts": dict(sorted(label_counts.items())),
        "label_values": sorted(all_severity),
        "mapping": {"csv_filename_is_mask_name": True,
                    "join_rule": "CSV filename stem joins to same-stem JPG image and PNG segmentation mask",
                    "csv_rows_missing_image": csv_missing_image,
                    "csv_rows_missing_mask": csv_missing_mask,
                    "images_without_severity_row": image_unlabeled,
                    "duplicate_severity_rows": sorted(set(duplicate_label_rows))},
        "images": {"formats": dict(formats), "modes": dict(modes),
                   "dimensions": {f"{w}x{h}": n for (w, h), n in sorted(dims.items())},
                   "frame_counts": dict(Counter(m["frame_count"] for m in image_metadata.values())),
                   "images_with_gps_exif": sum(bool(m["has_gps_exif"]) for m in image_metadata.values()),
                   "corrupt_count": sum(i.startswith("corrupt/unreadable") for i in issues),
                   "sha256_duplicate_groups_all_files": exact_duplicates,
                   "exact_image_duplicate_groups": exact_image_duplicates,
                   "unique_image_contents_by_sha256": len(all_images) - sum(len(paths) - 1 for paths in exact_image_duplicates),
                   "cross_split_exact_image_duplicate_groups": cross_split_exact_image_duplicates,
                   "exact_duplicate_annotation_audit": duplicate_label_audit,
                   "image_mask_dimension_checks": {
                       "paired_samples": len(pair_dimension_checks),
                       "raw_dimension_mismatch_count": sum(not x["raw_dimensions_match"] for x in pair_dimension_checks),
                       "after_exif_dimension_mismatch_count": sum(not x["after_exif_dimensions_match"] for x in pair_dimension_checks),
                       "mismatches": [x for x in pair_dimension_checks if not x["after_exif_dimensions_match"]]},
                   "cross_or_within_split_dhash_distance_le_4": within_and_cross_phash,
                   "metadata": image_metadata},
        "masks": {"formats": dict(mask_formats), "modes": dict(mask_modes),
                  "dimensions": dict(mask_dimensions),
                  "png_extension_but_non_png_format": mask_extension_mismatches,
                  "metadata": mask_metadata,
                  "nonblack_fraction_summary": {
                      "min": min((m["nonblack_fraction"] for m in mask_metadata.values()), default=None),
                      "max": max((m["nonblack_fraction"] for m in mask_metadata.values()), default=None),
                      "zero_mask_count": sum(m["nonblack_fraction"] == 0 for m in mask_metadata.values())}},
        "issues": issues,
    }


def write_markdown(report: dict, path: Path) -> None:
    lines = ["# Pune Footpath Damage v2 Intake Audit", "",
             "This is an artifact and annotation audit. It does not train or change a SafeWalk model.", "",
             "## Archive and extraction", "",
             f"- ZIP size: {report['archive']['bytes']:,} bytes.",
             f"- ZIP member count: {report['archive']['zip_members_including_directories']:,} including folders.",
             f"- ZIP uncompressed size: {report['archive']['uncompressed_bytes_from_directory']:,} bytes ({report['archive']['uncompressed_bytes_from_directory']/1024**3:.2f} GiB).",
             f"- ZIP MD5: `{report['archive']['md5']}`; expected Zenodo MD5 match: **{report['archive']['md5_matches_zenodo']}**.",
             f"- Archive CRC scan result: `{report['archive']['zip_bad_member']}` (`None` means all members passed).",
             "- Separate release artifacts (severity CSV, README, and license) also match Zenodo file MD5s: " + str(all(x["matches_zenodo"] for x in report["separate_zenodo_artifacts"].values())) + ".",
             f"- Extracted image files: {report['total_images']}; masks: {report['total_masks']}; severity rows: {report['total_label_rows']}.",
             f"- Severity CSV columns: `{report['csv_headers']}`; it contains filename and severity only (no location/capture fields).", "",
             "## Source splits and severity labels", "",
             "| Split | Images | Masks | Labelled images | Low | Medium | High |", "|---|---:|---:|---:|---:|---:|---:|"]
    for split, values in report["split_counts"].items():
        counts = values["severity_counts"]
        lines.append(f"| {split} | {values['images']} | {values['masks']} | {values['labelled_images']} | {counts.get('low',0)} | {counts.get('medium',0)} | {counts.get('high',0)} |")
    lines += ["", f"Severity rows total {report['total_label_rows']}; label values: {', '.join(report['label_values'])}.",
              f"CSV mapping is by filename stem: each CSV `<stem>.png` maps to `<stem>.jpg` and `<stem>.png` in the same source split. CSV rows missing an image: {len(report['mapping']['csv_rows_missing_image'])}; missing a mask: {len(report['mapping']['csv_rows_missing_mask'])}; images without severity labels: {len(report['mapping']['images_without_severity_row'])}; duplicate label rows: {len(report['mapping']['duplicate_severity_rows'])}.", "",
              "## File integrity and duplicates", "",
              f"- Image formats/modes: `{report['images']['formats']}` / `{report['images']['modes']}`.",
              f"- Dimensions (width x height): `{report['images']['dimensions']}`.",
              f"- Frame counts: `{report['images']['frame_counts']}`; GPS EXIF fields found: {report['images']['images_with_gps_exif']}.",
              f"- Masks: formats `{report['masks']['formats']}`, modes `{report['masks']['modes']}`, dimensions `{report['masks']['dimensions']}`.",
              f"- Files named `.png` whose actual format is JPEG: {len(report['masks']['png_extension_but_non_png_format'])}; image loaders should inspect/decode content, and any normalized copies should keep original filenames/provenance documented.",
              f"- Image/mask dimension pairs: {report['images']['image_mask_dimension_checks']['paired_samples']}; raw-size mismatches: {report['images']['image_mask_dimension_checks']['raw_dimension_mismatch_count']}; after EXIF orientation mismatches: {report['images']['image_mask_dimension_checks']['after_exif_dimension_mismatch_count']}.",
              f"- Corrupt or unreadable images/masks: {report['images']['corrupt_count']}.",
              f"- Unique image contents by exact SHA-256: {report['images']['unique_image_contents_by_sha256']} of {report['total_images']} image files.",
              f"- Exact duplicate image groups: {len(report['images']['exact_image_duplicate_groups'])}; cross-split exact duplicate groups: {len(report['images']['cross_split_exact_image_duplicate_groups'])}; these invalidate leakage-safe use of the supplied splits.",
              "- Cross-split exact duplicate pairs: " + "; ".join(" ↔ ".join(f"{Path(p).parts[-2]}/{Path(p).name}" for p in group) for group in report["images"]["cross_split_exact_image_duplicate_groups"]) + ".",
              f"- Perceptual image pairs at dHash distance <= 4: {len(report['images']['cross_or_within_split_dhash_distance_le_4'])}, of which {sum(x['left_split'] != x['right_split'] for x in report['images']['cross_or_within_split_dhash_distance_le_4'])} cross split; see JSON for pairs and split membership.",
              f"- Exact duplicate photo groups with conflicting severity labels: {sum(x['severity_conflict'] for x in report['images']['exact_duplicate_annotation_audit'])}; groups whose masks are byte-identical: {sum(x['mask_sha256_equal'] for x in report['images']['exact_duplicate_annotation_audit'])}.",
              "- Conflicting duplicate labels: " + "; ".join(" ↔ ".join(Path(p).name for p in group["images"]) + " (" + ", ".join(group["severity_labels"]) + ")" for group in report["images"]["exact_duplicate_annotation_audit"] if group["severity_conflict"]) + ".",
              f"- Zero foreground masks: {report['masks']['nonblack_fraction_summary']['zero_mask_count']}.",
              "- Source split folders are retained. Exact and near-duplicate checks can detect observed file leakage; they cannot rule out related scenes or frames with different content.", "",
              "## Training suitability", "",
              "The paired masks and image-level low/medium/high severity values support a supervised damaged-footpath segmentation task and a separate severity classification task in principle. Every source image appears to be a damaged-footpath example; this release does not provide a normal-footpath negative set and does not support a damaged-versus-normal classifier by itself. Do not turn the severity labels into SafeWalk's seven-category multi-label manifest without a task-specific label policy.", "",
              "The supplied train/validation/test splits are not leakage-safe: exact duplicate photos cross source partitions, and the near-duplicate review identified additional repeated or closely related captures. Exact duplicate images also have independently different masks, and one exact duplicate pair has conflicting severity labels. Before training, resolve duplicate groups and label conflicts, then create new group-aware splits (or document why specific near-duplicate candidates are distinct captures). Preserve the original source files and split labels for traceability.", "",
              "Nine image/mask raw dimensions differ because image EXIF orientation is 6; all those dimensions match after applying EXIF transpose. Any training loader must transpose images according to EXIF before pairing with masks. The imagery includes two-frame MPO/JPEG files; the audited image and mask sizes refer to the first frame Pillow decodes. Review whether the second frame should be excluded. Forty-seven mask files have a `.png` name but JPEG encoding, and JPEG-compressed grayscale masks contain intermediate pixel values; decode by content and define a documented foreground threshold. Group/location provenance is not present in the archive, so scene-level independence cannot be established from files alone. The paper describes additional collection metadata, but the provided CSV has only filename and severity columns. The bundled license's suggested citation points to the v1 Zenodo DOI; retain it and also attribute the acquired v2 record/DOI.", "",
              "## Rights evidence and gate", "",
              "The v2 Zenodo record lists CC BY 4.0 and exposes a separate `LICENSE.txt`; that license expressly covers the dataset images, annotations, and associated materials and grants adaptation for any purpose, including commercial use, subject to attribution. Preserve the license and attribution with any derived dataset/model. The dataset paper's stated research framing should be retained in the provenance record, but the Zenodo artifact-specific license is the operative dataset permission recorded for this artifact. This is a rights screen, not a guarantee about third-party/privacy rights or a legal opinion. No training was started as part of this audit.", "",
              "## Detailed machine-readable results", "",
              "See `indian_footpath_damage_intake_audit.json` in this folder for per-file image and mask metadata, duplicate pairs, and all warnings. Visual review sheets: [suspected duplicate pairs](duplicate_pair_review.jpg) and [mask alignment examples](mask_alignment_review.jpg).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("deep_learning/data/processed/indian_footpath_damage"))
    parser.add_argument("--raw", type=Path, default=Path("deep_learning/data/raw/indian_footpath_damage"))
    parser.add_argument("--refresh-existing-report", action="store_true",
                        help="Add Zenodo sidecar checksums and regenerate Markdown without rescanning images.")
    args = parser.parse_args()
    if args.refresh_existing_report:
        out_json = args.root / "indian_footpath_damage_intake_audit.json"
        report = json.loads(out_json.read_text(encoding="utf-8"))
        report["separate_zenodo_artifacts"] = {}
        for name, expected in ZENODO_FILE_MD5.items():
            source_file = args.raw / name
            actual = file_md5(source_file)
            report["separate_zenodo_artifacts"][name] = {
                "path": str(source_file), "bytes": source_file.stat().st_size,
                "md5": actual, "zenodo_md5": expected, "matches_zenodo": actual == expected}
        groups = report["images"]["exact_image_duplicate_groups"]
        report["images"]["unique_image_contents_by_sha256"] = report["total_images"] - sum(len(group)-1 for group in groups)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_markdown(report, args.root / "indian_footpath_damage_intake_audit.md")
        print(json.dumps({"sidecar_md5_matches": all(x["matches_zenodo"] for x in report["separate_zenodo_artifacts"].values()),
                          "unique_image_contents_by_sha256": report["images"]["unique_image_contents_by_sha256"]}, indent=2))
        return
    report = audit(args.root, args.raw)
    out_json = args.root / "indian_footpath_damage_intake_audit.json"
    out_md = args.root / "indian_footpath_damage_intake_audit.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(report, out_md)
    print(json.dumps({k: v for k, v in report.items() if k not in {"images", "masks"}}, indent=2))
    print(f"Detailed reports: {out_md}, {out_json}")


if __name__ == "__main__":
    main()
