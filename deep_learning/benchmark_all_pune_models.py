"""Record CPU forward latency and file size for every completed Pune checkpoint."""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .footpath_multitask import FootpathMultiTaskNet
from .pune_segmentation_models import build_segmentation_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_pune_separate import SegmentationNet, SeverityNet


def make_input(image: Image.Image, size: int) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = min(size / image.width, size / image.height)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(((array - 0.5) / 0.5).copy()).permute(2, 0, 1).unsqueeze(0)


def load_model(path: Path, checkpoint: dict) -> torch.nn.Module:
    if path.parent.name in {"pune_footpath_multitask", "pune_footpath_multitask_weighted"}:
        model = FootpathMultiTaskNet()
    elif path.name == "best_segmentation.pt":
        model = SegmentationNet()
    elif path.name == "best_severity.pt":
        model = SeverityNet()
    else:
        model = build_segmentation_model(checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    with (data_dir / "validation.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    sample = next(r for r in rows if r.get("source_id") == "indian_footpath_zenodo_v2")
    image_path = data_dir / sample["image_path"]
    with Image.open(image_path) as im:
        image = im.copy()

    files = [
        root / "outputs/pune_footpath_multitask/best_multitask_footpath.pt",
        root / "outputs/pune_footpath_multitask_weighted/best_multitask_footpath.pt",
        root / "outputs/pune_footpath_separate_v1/best_segmentation.pt",
        root / "outputs/pune_footpath_separate_v1/best_severity.pt",
        root / "outputs/pune_footpath_mnv3_improvement_20261202/mobilenet_v3_small/best_model.pt",
        root / "outputs/pune_footpath_mnv3_improvement_20261202/mobilenet_v3_large/best_model.pt",
    ]
    results = {}
    for path in files:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = load_model(path, checkpoint)
        tensor = make_input(image, int(checkpoint.get("image_size", 256)))
        with torch.inference_mode():
            for _ in range(4):
                model(tensor)
            times = []
            for _ in range(20):
                started = time.perf_counter()
                model(tensor)
                times.append((time.perf_counter() - started) * 1000)
        parameters = sum(p.numel() for p in model.parameters())
        results[str(path.relative_to(root.parent)).replace("\\", "/")] = {
            "bytes": path.stat().st_size,
            "parameters": parameters,
            "image_size": int(checkpoint.get("image_size", 256)),
            "latency_scope": "CPU model forward only; preprocessing, model load and postprocessing excluded",
            "sample": str(image_path.relative_to(data_dir)).replace("\\", "/"),
            "sample_manifest_split": "validation",
            "warmup_calls_excluded": 4,
            "measured_calls": 20,
            "median_ms": statistics.median(times),
            "p90_ms": sorted(times)[18],
            "mean_ms": statistics.mean(times),
        }
    report = {
        "device": "CPU; installed PyTorch is CPU-only",
        "timing_method": "single fixed validation-manifest image, 4 warmups and 20 timed model-forward calls per checkpoint",
        "results": results,
        "limitations": [
            "Latency is not an accuracy metric and is not an end-to-end API measurement.",
            "The validation image is used only for timing; no labels are read by this benchmark.",
            "These models are experimental and are not approved for deployment.",
        ],
    }
    out = root / "evaluations/pune_checkpoint_size_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
