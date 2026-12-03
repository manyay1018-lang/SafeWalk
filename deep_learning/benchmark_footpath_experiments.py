"""Measure end-to-end CPU latency for existing Pune experimental checkpoints."""
from __future__ import annotations

import csv
import io
import json
import statistics
import time
from pathlib import Path

from . import pune_experimental_inference as inference


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    with (data_dir / "validation.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r.get("source_id") == "indian_footpath_zenodo_v2")
    image_path = data_dir / row["image_path"]
    payload = image_path.read_bytes()
    candidates = inference.CHECKPOINT_CANDIDATES
    results = {}
    for checkpoint in candidates:
        if not checkpoint.is_file():
            continue
        inference.CHECKPOINT_CANDIDATES = (checkpoint,)
        inference._model = None
        inference._checkpoint_metadata = None
        # First call includes model load and is deliberately excluded from latency.
        inference.infer_footpath_experimental(payload)
        for _ in range(3):
            inference.infer_footpath_experimental(payload)
        samples = []
        for _ in range(20):
            started = time.perf_counter()
            inference.infer_footpath_experimental(payload)
            samples.append((time.perf_counter() - started) * 1000)
        results[checkpoint.parent.name] = {
            "checkpoint": str(checkpoint.relative_to(root.parent)).replace("\\", "/"),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "latency_scope": "end-to-end image decode, CPU model inference, mask resize and PNG/base64 encoding",
            "input_image": str(image_path.relative_to(data_dir)).replace("\\", "/"),
            "input_split": "validation manifest; original source folder is Train; no labels or metrics were computed",
            "device": "cpu",
            "warmup_calls_excluded": 4,
            "measured_calls": len(samples),
            "median_ms": statistics.median(samples),
            "p90_ms": percentile(samples, 0.90),
            "mean_ms": statistics.mean(samples),
        }
    report = {
        "experiment": "pune_footpath_mnv3_improvement_20261202",
        "benchmark_method": "one fixed validation image, model load excluded, 3 warmups, 20 timed end-to-end calls per checkpoint",
        "device": "CPU; installed PyTorch is CPU-only",
        "results": results,
        "limitations": [
            "Latency on one image does not establish accuracy or field performance.",
            "The checkpoints remain research-only and are not recommended for product use.",
        ],
    }
    out = root / "evaluations" / "pune_footpath_inference_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
