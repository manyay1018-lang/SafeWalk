"""Verify and prepare the public UMBRELLA streetlight example archive.

Preserves the downloaded outer archive and each nested pole archive. The
source labels describe operational faults, not confirmed hardware breakage.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "raw" / "umbrella_streetlight" / "streetcare-dataset-example.zip"
EXTRACTED = DATA / "raw" / "umbrella_streetlight" / "extracted"
SOURCE_ROOT = "streetcare-dataset-example"
EXPECTED_MD5 = "c87d9cffcc75a92e1843e9c17a0d3f21"
CONFIDENCE_MIN = 0.90
POLE_SPLITS = {
    "train": {
        "RSE-A-G-4-C", "RSS-A-2-C", "RSE-46-C", "RSE-6-C", "RSE-A-11-C",
        "RSE-A-12-C", "RSE-A-14-C", "RSE-A-19-C", "RSE-A-21-C",
        "RSE-A-G-5-C", "RSE-A-G-8-C",
    },
    "validation": {"RSE-16-C", "RSE-L-A-5-C", "RSS-12-C"},
    "test": {"RSE-L-1-C", "RSS-47-C", "RSS-A-38-C"},
}
LABELS = (
    "normal_infrastructure", "damaged_footpath", "blocked_footpath", "flooding",
    "broken_streetlight", "missing_sign", "damaged_road",
)


def safe_target(base: Path, member: str) -> Path:
    rel = PurePosixPath(member)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe archive path: {member}")
    target = base.joinpath(*rel.parts)
    if base.resolve() not in target.resolve().parents and target.resolve() != base.resolve():
        raise ValueError(f"Archive path escapes extraction root: {member}")
    return target


def extract_member(zf: zipfile.ZipFile, name: str, base: Path) -> Path:
    target = safe_target(base, name)
    if name.endswith("/"):
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(name) as src, target.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
    return target


def main() -> int:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    digest = hashlib.md5(usedforsecurity=False)
    with ARCHIVE.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_MD5:
        raise ValueError(f"Archive MD5 mismatch: {digest.hexdigest()}")

    EXTRACTED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as outer:
        bad = outer.testzip()
        if bad:
            raise ValueError(f"Outer archive CRC failure: {bad}")
        for info in outer.infolist():
            extract_member(outer, info.filename, EXTRACTED)

    root = EXTRACTED / SOURCE_ROOT
    metadata = root / "streetlights-example.csv"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    with metadata.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    expected_poles = set(POLE_SPLITS["train"] | POLE_SPLITS["validation"] | POLE_SPLITS["test"])
    observed_poles = {row["serial"] for row in rows}
    if observed_poles != expected_poles:
        raise ValueError(f"Pole split mapping differs from archive IDs: {observed_poles ^ expected_poles}")

    per_pole = defaultdict(Counter)
    high_conf_rows = []
    unreadable = []
    missing = []
    for row in rows:
        serial = row["serial"]
        image_name = row["image_name"]
        image = root / f"{serial}.zip"  # Image resides in the preserved nested archive.
        if not image.is_file():
            missing.append(f"{serial}/{image_name}: nested pole archive missing")
            continue
        confidence = float(row["confidence"])
        if confidence >= CONFIDENCE_MIN:
            per_pole[serial][row["fault_detected"]] += 1
            high_conf_rows.append(row)

    # Extract each original nested pole archive into an adjacent image folder.
    for serial in sorted(observed_poles):
        nested_path = root / f"{serial}.zip"
        image_dir = EXTRACTED / "images_by_pole" / serial
        image_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(nested_path) as nested:
            bad = nested.testzip()
            if bad:
                raise ValueError(f"Nested archive CRC failure in {nested_path.name}: {bad}")
            for info in nested.infolist():
                if PurePosixPath(info.filename).suffix.lower() not in {".jpg", ".jpeg"}:
                    continue
                target = image_dir / PurePosixPath(info.filename).name
                if not target.exists():
                    with nested.open(info) as src, target.open("wb") as dst:
                        while chunk := src.read(1024 * 1024):
                            dst.write(chunk)

    for row in rows:
        serial, image_name = row["serial"], row["image_name"]
        path = EXTRACTED / "images_by_pole" / serial / Path(image_name).name
        if not path.is_file():
            missing.append(f"{serial}/{image_name}")
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            unreadable.append({"image": f"{serial}/{image_name}", "error": str(exc)})

    if missing or unreadable:
        raise ValueError(json.dumps({"missing": missing[:20], "unreadable": unreadable[:20]}))

    split_for_pole = {pole: split for split, poles in POLE_SPLITS.items() for pole in poles}
    out_dir = DATA / "processed" / "umbrella_streetlight"
    out_dir.mkdir(parents=True, exist_ok=True)
    source_manifest = out_dir / "source_label_manifest.csv"
    fields = ["image_path", "serial_group", "split", "fault_detected", "confidence",
              "daynight", "label_policy", *LABELS]
    counts = {split: Counter() for split in POLE_SPLITS}
    with source_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in high_conf_rows:
            serial = row["serial"]
            split = split_for_pole[serial]
            target = row["fault_detected"]
            values = {name: "?" for name in LABELS}
            values["broken_streetlight"] = target
            image_path = (Path("raw") / "umbrella_streetlight" / "extracted" /
                          "images_by_pole" / serial / Path(row["image_name"]).name).as_posix()
            writer.writerow({
                "image_path": image_path,
                "serial_group": f"umbrella:{serial}",
                "split": split,
                "fault_detected": target,
                "confidence": row["confidence"],
                "daynight": row["daynight"],
                "label_policy": "umbrella_operational_fault_proxy_confidence_ge_0.90_v1",
                **values,
            })
            counts[split]["images"] += 1
            counts[split]["positive" if target == "1" else "negative"] += 1
            counts[split][serial] += 1

    # Add this source to the standard manifests with one explicit source label;
    # all other categories stay unknown. Retain idempotency on repeat runs.
    added_to_split = Counter()
    with source_manifest.open(newline="", encoding="utf-8-sig") as f:
        source_rows = list(csv.DictReader(f))
    standard_fields = ["image_path", "group_id", "source_id", "label_policy_version",
                       "review_status", *LABELS]
    for split in POLE_SPLITS:
        manifest = DATA / f"{split}.csv"
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            existing = [r for r in csv.DictReader(f)
                        if r.get("source_id") != "umbrella_streetlight_example"]
        additions = []
        for row in source_rows:
            if row["split"] != split:
                continue
            additions.append({
                "image_path": row["image_path"],
                "group_id": row["serial_group"],
                "source_id": "umbrella_streetlight_example",
                "label_policy_version": row["label_policy"],
                "review_status": "source_annotation_approved",
                **{name: row[name] for name in LABELS},
            })
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=standard_fields)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(additions)
        added_to_split[split] = len(additions)

    report = {
        "source": "UMBRELLA streetcare example",
        "archive_md5": digest.hexdigest(),
        "outer_zip_crc": "passed",
        "nested_pole_zip_crc": "passed",
        "source_annotation_rows": len(rows),
        "image_files_verified": len(rows) - len(missing) - len(unreadable),
        "high_confidence_threshold": CONFIDENCE_MIN,
        "high_confidence_rows": len(high_conf_rows),
        "high_confidence_fault_positive": sum(v["1"] for v in per_pole.values()),
        "high_confidence_operational_negative": sum(v["0"] for v in per_pole.values()),
        "high_confidence_by_pole": {p: dict(per_pole[p]) for p in sorted(per_pole)},
        "split_counts": {split: dict(value) for split, value in counts.items()},
        "unknown_or_excluded_by_confidence": len(rows) - len(high_conf_rows),
        "rows_added_to_standard_manifests": dict(added_to_split),
        "limitations": [
            "Source labels indicate operational fault from expected day/night state, not confirmed physical breakage.",
            "Images are UK pole-mounted upward-facing camera frames, not Bangalore street-level phone photos.",
            "Only four pole groups have any high-confidence fault positives; this is insufficient independent-site diversity for a credible generalization claim.",
            "The `broken_streetlight` manifest label is an explicitly named operational-fault proxy; no product model is trained by this script.",
            "No GPS coordinates are copied into the derived manifest.",
        ],
        "manifest": str(source_manifest.relative_to(DATA)).replace("\\", "/"),
    }
    (out_dir / "acquisition_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "acquisition_audit.md").write_text(
        "# UMBRELLA example intake audit\n\n" +
        f"- Outer archive MD5: `{digest.hexdigest()}` (Zenodo checksum matched).\n" +
        "- Outer and nested ZIP CRC checks: passed.\n" +
        f"- Source annotation rows / readable matched images: {len(rows)} / {report['image_files_verified']}.\n" +
        f"- High-confidence (>=0.90) rows: {len(high_conf_rows)}; operational-fault positives: {report['high_confidence_fault_positive']}; operational negatives: {report['high_confidence_operational_negative']}.\n" +
        f"- Pole groups with positives: {sum(bool(v['1']) for v in per_pole.values())} of {len(per_pole)}.\n\n" +
        "The mapped label is an operational-fault proxy, not proof of broken hardware. It is a UK pole-camera domain, and there are only four positive pole groups. No model is trained or integrated from this source. See `acquisition_audit.json` for the group split and counts.\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": report, "manifest": str(source_manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
