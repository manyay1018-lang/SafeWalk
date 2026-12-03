"""Create a temporary contact sheet for human review of suspected duplicate photos."""
import json
from pathlib import Path, PureWindowsPath
import csv
from PIL import Image, ImageDraw, ImageFont, ImageOps

root = Path("deep_learning/data/processed/indian_footpath_damage")
data = json.loads((root / "indian_footpath_damage_intake_audit.json").read_text(encoding="utf-8"))
base = root
pairs = data["images"]["cross_or_within_split_dhash_distance_le_4"]
tile_w, tile_h = 520, 190
sheet = Image.new("RGB", (tile_w, len(pairs) * tile_h), (245, 245, 245))
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("arial.ttf", 14)
for index, pair in enumerate(pairs):
    y = index * tile_h
    paths = [base / PureWindowsPath(pair[side]) for side in ("left", "right")]
    for column, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((tile_w // 2, tile_h - 28))
        sheet.paste(image, (column * (tile_w // 2), y + 24))
    label = "d={} {} {} | {} {}".format(
        pair["dhash_distance"], pair["left_split"], Path(pair["left"]).name,
        pair["right_split"], Path(pair["right"]).name)
    draw.text((0, y + 3), label, fill=(0, 0, 0), font=font)
sheet.save(root / "duplicate_pair_review.jpg", quality=85)

raw = Path("deep_learning/data/raw/indian_footpath_damage")
with (raw / "severity_annotations.csv").open(newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
selected = {}
for row in rows:
    label = row["Footpath Damage Severity levels"].strip().lower()
    if label not in selected:
        selected[label] = row["Image_name"].strip()
rotated = "1071.png"
selected["orientation_check"] = rotated
tile_w, tile_h = 900, 280
review = Image.new("RGB", (tile_w, tile_h * len(selected)), (245, 245, 245))
draw = ImageDraw.Draw(review)
font = ImageFont.truetype("arial.ttf", 16)
for index, (label, mask_name) in enumerate(selected.items()):
    y = index * tile_h
    mask_path = next(base.rglob(mask_name))
    image_path = mask_path.with_suffix(".jpg")
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise ValueError(f"After EXIF orientation, dimensions differ for {image_path.name}: {image.size} vs {mask.size}")
    image.thumbnail((tile_w // 2, tile_h - 30))
    mask.thumbnail((tile_w // 2, tile_h - 30))
    overlay = image.copy()
    red = Image.new("RGB", image.size, (255, 0, 0))
    alpha = mask.point(lambda value: 100 if value else 0)
    overlay.paste(red, (0, 0), alpha)
    review.paste(image, (0, y + 24))
    review.paste(overlay, (tile_w // 2, y + 24))
    draw.text((0, y + 3), f"{label}: {mask_name} | image | red mask overlay", fill=(0, 0, 0), font=font)
review.save(root / "mask_alignment_review.jpg", quality=85)
