"""Create lossless, orientation-corrected 320px cache without changing source files."""
from __future__ import annotations

import csv
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

DATA_ROOT = Path("deep_learning/data/processed/indian_footpath_damage")
PREPARED = DATA_ROOT / "prepared"
CACHE = PREPARED / "cache"
SIZE = 320
THRESHOLD = 128


def letterbox(image: Image.Image, mask: Image.Image, size: int):
    scale = min(size / image.width, size / image.height)
    dims = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(dims, Image.Resampling.BICUBIC)
    mask = mask.resize(dims, Image.Resampling.NEAREST)
    x, y = (size - dims[0]) // 2, (size - dims[1]) // 2
    out_image = Image.new("RGB", (size, size), (0, 0, 0))
    out_mask = Image.new("L", (size, size), 0)
    out_image.paste(image, (x, y))
    out_mask.paste(mask, (x, y))
    return out_image, out_mask


def prepare_one(item):
    row, size, threshold = item
    image_path = DATA_ROOT / row["image_path"]
    mask_path = DATA_ROOT / row["mask_path"]
    cache_image_rel = f"prepared/cache/images/{row['new_split']}/{image_path.stem}.png"
    cache_mask_rel = f"prepared/cache/masks/{row['new_split']}/{image_path.stem}.png"
    out_image_path, out_mask_path = DATA_ROOT / cache_image_rel, DATA_ROOT / cache_mask_rel
    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        source.seek(0)
        image_format = source.format
        image_orientation = source.getexif().get(274, 1)
        image = ImageOps.exif_transpose(source).convert("RGB")
    with Image.open(mask_path) as source:
        mask_format = source.format
        mask_orientation = source.getexif().get(274, 1)
        mask = ImageOps.exif_transpose(source).convert("L")
    if image.size != mask.size:
        raise ValueError(f"orientation-corrected mismatch: {image_path} {image.size} / {mask_path} {mask.size}")
    image, mask = letterbox(image, mask, size)
    mask = mask.point(lambda value: 255 if value >= threshold else 0)
    image.save(out_image_path, format="PNG", optimize=False)
    mask.save(out_mask_path, format="PNG", optimize=False)
    return {"image_path": row["image_path"], "mask_path": row["mask_path"],
        "cache_image_path": cache_image_rel,
        "cache_mask_path": cache_mask_rel,
        "source_split": row["source_split"], "new_split": row["new_split"],
        "severity": row["severity"], "duplicate_group_id": row["duplicate_group_id"],
        "source_image_format": image_format, "source_mask_format": mask_format,
        "image_exif_orientation": image_orientation, "mask_exif_orientation": mask_orientation,
        "cache_width": size, "cache_height": size, "mask_threshold": threshold}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=SIZE)
    size = parser.parse_args().size
    rows = []
    for split in ("train", "validation", "test"):
        with (PREPARED / "splits" / f"{split}.csv").open(newline="", encoding="utf-8-sig") as stream:
            rows.extend(csv.DictReader(stream))
    items = [(row, size, THRESHOLD) for row in rows]
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(prepare_one, item) for item in items]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 50 == 0 or index == len(futures):
                print(f"cached {index}/{len(futures)}", flush=True)
    results.sort(key=lambda row: (row["new_split"], row["image_path"]))
    index_path = CACHE / "cache_index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = {"samples": len(results), "cache_dimensions": [size, size],
        "cache_image_format": "PNG RGB (lossless)", "cache_mask_format": "PNG grayscale binary",
        "source_files_modified": False, "source_frame_policy": "MPO frame 0 only",
        "orientation": "EXIF transpose applied to image and mask before checking dimensions",
        "mask_threshold": THRESHOLD, "resampling": {"image": "bicubic", "mask": "nearest"},
        "split_counts": {split: sum(row["new_split"] == split for row in results) for split in ("train", "validation", "test")},
        "index": str(index_path)}
    (CACHE / "cache_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
