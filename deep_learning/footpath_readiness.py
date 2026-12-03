"""Write a pre-training readiness report for the Pune v2 multitask experiment."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torchvision

DATA_ROOT = Path("deep_learning/data/processed/indian_footpath_damage")
PREPARED = DATA_ROOT / "prepared"
CLASS_NAMES = ["low", "medium", "high"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()
    quality = json.loads((PREPARED / "quality_resolution.json").read_text(encoding="utf-8"))
    audit = json.loads((DATA_ROOT / "indian_footpath_damage_intake_audit.json").read_text(encoding="utf-8"))
    split_rows = {}
    missing_paths = []
    group_assignments = defaultdict(set)
    for split in ("train", "validation", "test"):
        path = PREPARED / "splits" / f"{split}.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        labels = Counter(row["severity"] for row in rows)
        split_rows[split] = {"samples": len(rows), "severity_counts": dict(labels), "groups": len({r["duplicate_group_id"] for r in rows})}
        for row in rows:
            for key in ("image_path", "mask_path"):
                if not (DATA_ROOT / row[key]).is_file():
                    missing_paths.append(f"{split}:{row[key]}")
            group_assignments[row["duplicate_group_id"]].add(split)
    groups_crossing = {group: sorted(splits) for group, splits in group_assignments.items() if len(splits) > 1}
    pair_review = list(csv.DictReader((PREPARED / "reviewed_perceptual_pairs.csv").open(newline="", encoding="utf-8-sig")))
    related_pairs_crossing = [f"{p['left']} / {p['right']}" for p in pair_review
        if p["decision"] == "visually_related_group" and p["new_split_check"].lower() != "true"]
    excluded = list(csv.DictReader((PREPARED / "excluded_samples.csv").open(newline="", encoding="utf-8-sig")))
    unresolved = list(csv.DictReader((PREPARED / "unresolved_exact_duplicate_masks.csv").open(newline="", encoding="utf-8-sig")))
    duplicate_status = list(csv.DictReader((PREPARED / "duplicate_groups_and_sample_status.csv").open(newline="", encoding="utf-8-sig")))
    excluded_image_paths = {row["image_path"] for row in excluded}
    cache_index_path = PREPARED / "cache/cache_index.csv"
    cache_rows = list(csv.DictReader(cache_index_path.open(newline="", encoding="utf-8-sig"))) if cache_index_path.is_file() else []
    cache_missing = [row[k] for row in cache_rows for k in ("cache_image_path", "cache_mask_path")
                     if not (DATA_ROOT / row[k]).is_file()]
    exact_dupe_paths = {row["image_path"] for row in duplicate_status
                        if row["preparation_status"] == "excluded_unresolved_exact_duplicate_masks"}
    gpu_query = None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10, check=False)
        gpu_query = result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        gpu_query = None
    ram_available = None
    try:
        import psutil
        ram_available = psutil.virtual_memory().available
    except ImportError:
        pass

    checks = {
        "all_583_images_masks_and_labels_matched": audit["total_images"] == audit["total_masks"] == audit["total_label_rows"] == 583 and not audit["mapping"]["csv_rows_missing_image"] and not audit["mapping"]["csv_rows_missing_mask"],
        "all_files_decodable": audit["images"]["corrupt_count"] == 0,
        "all_image_mask_pairs_align_after_exif": quality["quality"]["after_exif_image_mask_dimension_mismatch_count"] == 0,
        "mask_threshold_supported_by_histogram": quality["quality"]["mask_ambiguous_band_pixels_32_223"] == 0,
        "all_exact_duplicate_images_excluded": len(exact_dupe_paths) == 18,
        "severity_conflict_unresolved_and_excluded": any("4008.jpg" in x["images"] and "1092.jpg" in x["images"] for x in unresolved) and len([x for x in excluded if Path(x["image_path"]).stem in {"4008", "1092"}]) == 2,
        "no_duplicate_groups_cross_new_splits": not groups_crossing,
        "no_reviewed_related_pairs_cross_new_splits": not related_pairs_crossing,
        "all_manifests_reference_existing_files": not missing_paths,
        "all_565_preprocessed_cache_pairs_exist": len(cache_rows) == 565 and not cache_missing,
        "all_severity_classes_in_every_split": all(all(split_rows[s]["severity_counts"].get(c, 0) > 0 for c in CLASS_NAMES) for s in split_rows),
        "pytorch_available": True,
        "torchvision_available": True,
    }
    blockers = [name for name, passed in checks.items() if not passed]
    ready = not blockers
    report = {
        "report": "Pune v2 pre-training readiness",
        "ready_for_training": ready,
        "status": "ready_for_exploratory_training" if ready else "blocked",
        "generated_before_training": True,
        "generated_before_retry_attempt": True,
        "training_started_at_generation": False,
        "prior_attempts": [
            {"image_size": 512, "completed_epochs": 0, "checkpoint_written": False,
             "status": "interrupted_during_first_epoch_after_CPU_runtime_proved_too_slow"},
            {"image_size": 320, "completed_epochs": 1, "validation_metrics_persisted": False,
             "checkpoint_written": False, "status": "runner_logging_exception_after_validation; no metric or checkpoint artifact retained"},
            {"image_size": 256, "completed_epochs": 3, "checkpoint_written": True,
             "evaluation": "../outputs/pune_footpath_multitask/evaluation.json",
             "status": "completed_exploratory_baseline_but_degenerate_all_background_segmentation_and_all_medium_classification"}],
        "checks": checks,
        "blocking_reasons": blockers,
        "counts": {"usable_prepared_images": sum(v["samples"] for v in split_rows.values()),
                   "usable_prepared_masks": sum(v["samples"] for v in split_rows.values()),
                   "severity_labeled_samples": sum(v["samples"] for v in split_rows.values()),
                   "excluded_exact_duplicate_rows": len(excluded),
                   "exact_duplicate_groups_excluded": len(unresolved),
                   "unresolved_severity_conflict_groups": sum(str(x["severity_conflict"]).lower() == "true" for x in unresolved),
                   "reviewed_perceptual_pairs": len(pair_review),
                   "visually_related_groups_or_pairs": quality["perceptual_pair_decisions"].get("visually_related_group", 0),
                   "distinct_hash_collisions_not_grouped": quality["perceptual_pair_decisions"].get("visually_distinct_hash_collision", 0)},
        "cache": {"samples": len(cache_rows), "missing_files": cache_missing,
                  "format": "lossless PNG RGB image + binary grayscale mask", "size": [args.image_size, args.image_size]},
        "split_sizes_and_severity": split_rows,
        "split_ratio": {s: round(v["samples"] / max(1, sum(x["samples"] for x in split_rows.values())), 4) for s, v in split_rows.items()},
        "preprocessing": {"source_image": "MPO frame 0 (or sole JPEG frame); frame 1 is unlabelled 1616x1080 auxiliary content and is not a separate sample.",
            "image_orientation": "PIL ImageOps.exif_transpose before image-mask size check and resize.",
            "mask_decode": "Pillow content-signature decoder; actual encoding may be PNG or JPEG even when extension is .png.",
            "mask_orientation": "Apply ImageOps.exif_transpose to both. All 583 masks report orientation 1; image orientations are 574 at 1 and 9 at 6.",
            "mask_foreground_threshold": 128,
            "mask_threshold_evidence": "0 pixels are in grayscale values 32–223; foreground fraction is identical for thresholds 32, 64, 128, 192 and 224. PNG masks use 0/255; JPEG compression produces near-black/near-white edge values only.",
            "resize": f"Aspect-preserving {args.image_size}x{args.image_size} letterbox; RGB image bicubic; binary mask nearest-neighbor; pad mask with background. Lossless PNG cache created once, source unchanged.",
            "image_normalization": "RGB [0,255] to [-1,1]. Training-only horizontal flips.",
            "source_files_modified": False, "cache_manifest": "prepared/cache/cache_index.csv"},
        "duplicate_and_exclusion_policy": {"exact_duplicate_images": "All 18 rows in nine exact groups excluded because their image bytes match while their masks differ; no mask chosen.",
            "perceptual_review": "All 38 dHash<=4 pairs visually reviewed; 27 related pairs conservatively grouped, two false-positive hash collisions not grouped, nine exact duplicate groups grouped and excluded.",
            "severity_conflict": "4008.jpg high vs 1092.jpg medium unresolved; both samples excluded; source CSV labels unchanged.",
            "excluded_manifest": "excluded_samples.csv", "unresolved_mask_groups": "unresolved_exact_duplicate_masks.csv",
            "unresolved_severity_groups": "unresolved_severity_conflicts.csv"},
        "mask_alignment": {"pairs_checked": 583,
            "raw_dimension_mismatch": quality["quality"]["raw_image_mask_dimension_mismatch_count"],
            "mismatch_after_exif": quality["quality"]["after_exif_image_mask_dimension_mismatch_count"],
            "zero_masks": quality["quality"]["zero_mask_count"],
            "visual_samples": "prepared/mask_alignment_review.jpg"},
        "remaining_uncertainties": ["Nine exact duplicate groups have different masks and remain excluded pending annotation adjudication.",
            "One exact duplicate group has conflicting severity labels high/medium; both source labels remain unchanged and both samples are excluded.",
            "Only representative masks were visually reviewed; the full mask set has not received independent civil-engineering re-annotation.",
            "No capture/location metadata is present, so scene-level independence cannot be guaranteed.",
            "Pune-only imagery limits geographic generalization; the dataset contains no normal-footpath negatives."],
        "training_plan": {"task": "Joint binary damage segmentation and 3-class severity classification.",
            "architecture": "TorchVision MobileNetV3-Small encoder + compact U-Net decoder and severity head.",
            "initialization": "Random initialization; no pretrained model weights loaded, avoiding unclear pretrained-data commercial rights.",
            "input_size": args.image_size, "batch_size": args.batch_size, "maximum_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "minimum_epochs": 8,
            "segmentation_positive_weight": 5.0,
            "segmentation_probability_threshold": "selected on validation set by mean-image Dice, then micro Dice",
            "optimizer": "AdamW", "selection": "Mean-image validation Dice and severity macro-F1 average.",
            "evaluation": "Held-out test segmentation Dice/IoU/precision/recall and severity accuracy/balanced accuracy/macro-F1/confusion matrix."},
        "hardware_and_framework": {"gpu_present": gpu_query is not None, "gpu_query": gpu_query,
            "torch_cuda_available": torch.cuda.is_available(), "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__, "device_plan": "CPU; installed PyTorch and TorchVision builds are CPU-only.",
            "cpu_logical_processors": os.cpu_count(), "ram_available_bytes": ram_available,
            "framework_note": "TensorFlow remains blocked by the existing Windows Application Control policy; PyTorch CPU is available. No policy bypass or dependency installation attempted.",
            "runtime_note": "512px CPU attempt was impractically slow; the 320px attempt hit a logging exception; the 256px baseline completed three epochs but collapsed to all-background masks and all-medium severity predictions. The current retry uses cached 256px samples, positive-weighted segmentation BCE, validation-tuned segmentation threshold, and eight CPU threads."},
        "attribution": "Chakurkar et al. (2025), Indian Footpath Damage Dataset v2, Zenodo DOI 10.5281/zenodo.17154852, CC BY 4.0; retain LICENSE.txt, cite v2, and disclose preprocessing/duplicate exclusions.",
    }
    (PREPARED / "readiness_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(report)
    print(json.dumps({"ready_for_training": ready, "blocking_reasons": blockers,
        "counts": report["counts"], "splits": split_rows, "hardware": report["hardware_and_framework"]}, indent=2))


def write_markdown(report):
    q = report["preprocessing"]
    hw = report["hardware_and_framework"]
    lines = ["# Pune Footpath Model Readiness Report", "",
        f"**Status: {report['status']}**. This report records prior attempts and is generated before the weighted retry.", "",
        "## Usable data and exclusions", "",
        f"- Usable prepared samples: {report['counts']['usable_prepared_images']} images, {report['counts']['usable_prepared_masks']} masks, and {report['counts']['severity_labeled_samples']} severity labels.",
        f"- Excluded: {report['counts']['excluded_exact_duplicate_rows']} samples from {report['counts']['exact_duplicate_groups_excluded']} exact duplicate groups; all duplicate masks differ, so no representative annotation was selected.",
        "- The high/medium conflict for 4008.jpg and 1092.jpg is unresolved. Both labels remain unchanged and both samples are excluded.",
        f"- Reviewed perceptual pairs: {report['counts']['reviewed_perceptual_pairs']}; related pairs grouped: {report['counts']['visually_related_groups_or_pairs']}; visually distinct hash collisions left separate: {report['counts']['distinct_hash_collisions_not_grouped']}.", "",
        "## New group-aware splits", "",
        "| Split | Samples | Low | Medium | High | Share |", "|---|---:|---:|---:|---:|---:|"]
    for split, values in report["split_sizes_and_severity"].items():
        c = values["severity_counts"]
        lines.append(f"| {split} | {values['samples']} | {c.get('low',0)} | {c.get('medium',0)} | {c.get('high',0)} | {report['split_ratio'][split]:.1%} |")
    lines += ["", "All related duplicate-group members are confined to one split. Source split membership remains in each manifest. Scene-level independence cannot be guaranteed because capture/location metadata is absent.", "",
        "## Preprocessing and alignment", "",
        f"- Image: {q['image_orientation']} MPO frame policy: {q['source_image']}.",
        f"- Mask: {q['mask_decode']}; threshold {q['mask_foreground_threshold']}; {q['mask_threshold_evidence']}.",
        f"- Resize and normalization: {q['resize']} {q['image_normalization']}.",
        f"- Programmatic image-mask dimension checks: {report['mask_alignment']['pairs_checked']} pairs; mismatches after EXIF: {report['mask_alignment']['mismatch_after_exif']}; zero masks: {report['mask_alignment']['zero_masks']}.",
        f"- Visual samples: `{report['mask_alignment']['visual_samples']}`.", "",
        "## Remaining annotation uncertainties", ""]
    lines.extend(f"- {item}" for item in report["remaining_uncertainties"])
    lines += ["", "## Training plan and hardware", "",
        f"- {report['training_plan']['task']} Architecture: {report['training_plan']['architecture']}.",
        f"- Input {report['training_plan']['input_size']}px, batch {report['training_plan']['batch_size']}, up to {report['training_plan']['maximum_epochs']} epochs with patience {report['training_plan']['early_stopping_patience']} and minimum {report['training_plan']['minimum_epochs']} epochs; segmentation positive weight {report['training_plan']['segmentation_positive_weight']}, threshold selected on validation data.",
        f"- Initialization: {report['training_plan']['initialization']}.",
        f"- Requested device: {hw['device_plan']}; physical GPU: {hw['gpu_query'] or 'not detected'}; CUDA usable in PyTorch: {hw['torch_cuda_available']}.",
        f"- Frameworks: PyTorch {hw['torch_version']}, TorchVision {hw['torchvision_version']}; available RAM at report time: {hw['ram_available_bytes']} bytes.",
        f"- {hw['framework_note']}", "",
        "## Readiness checks", ""]
    lines.extend(f"- {'PASS' if passed else 'BLOCK'}: {name.replace('_',' ')}" for name, passed in report["checks"].items())
    if report["blocking_reasons"]:
        lines += ["", "Blocking reasons:", ""]
        lines.extend(f"- {reason}" for reason in report["blocking_reasons"])
    lines.append("")
    (PREPARED / "readiness_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
