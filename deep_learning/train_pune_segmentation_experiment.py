"""Train standalone Pune segmentation experiments without touching test data."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch import nn
from torch.utils.data import DataLoader, Dataset

from footpath_multitask import PREPARED, soft_dice_loss
from pune_segmentation_models import build_segmentation_model

SEED = 20261202
DEFAULT_OUT = Path("deep_learning/outputs/pune_footpath_mnv3_improvement_20261202")
IMAGE_SIZE = 256


class PuneSegmentationDataset(Dataset):
    def __init__(self, split: str, augment: bool):
        if split not in {"train", "validation"}:
            raise ValueError("This experiment intentionally supports train/validation only.")
        self.split = split
        self.augment = augment
        with (PREPARED / "splits" / f"{split}.csv").open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        expected_split = "train" if split == "train" else "validation"
        if any(row.get("new_split") != expected_split for row in self.rows):
            raise ValueError(f"Unexpected split membership in {split}.csv")
        self.cache_root = PREPARED / "cache"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        stem = Path(row["image_path"]).stem
        image_path = self.cache_root / "images" / self.split / f"{stem}.png"
        mask_path = self.cache_root / "masks" / self.split / f"{stem}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Prepared cache pair is missing for {row['image_path']}")
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as im:
            mask = im.convert("L")

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # Keep ground/sky orientation intact; only apply small, synchronized tilt.
            if random.random() < 0.35:
                angle = random.uniform(-5.0, 5.0)
                image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - 0.5) / 0.5
        mask_array = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        return (torch.from_numpy(image_array.copy()).permute(2, 0, 1),
                torch.from_numpy(mask_array.copy()).unsqueeze(0))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_from_counts(tp: int, fp: int, fn: int):
    return {
        "pixel_precision": tp / max(1, tp + fp),
        "pixel_recall": tp / max(1, tp + fn),
        "micro_dice": 2 * tp / max(1, 2 * tp + fp + fn),
        "micro_iou": tp / max(1, tp + fp + fn),
        "tp": tp, "fp": fp, "fn": fn,
    }


def batch_counts(logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5):
    prediction = torch.sigmoid(logits) >= threshold
    target = masks >= 0.5
    return (int((prediction & target).sum().item()),
            int((prediction & ~target).sum().item()),
            int((~prediction & target).sum().item()))


@torch.no_grad()
def validate(model, loader, device, bce):
    model.eval()
    total_loss = 0.0
    count = 0
    probabilities, targets = [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = 0.5 * bce(logits, masks) + 0.5 * soft_dice_loss(logits, masks)
        total_loss += float(loss.item()) * len(images)
        count += len(images)
        probabilities.extend(torch.sigmoid(logits).cpu().numpy()[:, 0])
        targets.extend((masks >= 0.5).cpu().numpy()[:, 0])

    candidates = []
    for threshold in np.arange(0.2, 0.901, 0.025):
        tp = fp = fn = 0
        per_image_dice = []
        for probability, target in zip(probabilities, targets):
            pred = probability >= threshold
            local_tp = int((pred & target).sum())
            local_fp = int((pred & ~target).sum())
            local_fn = int((~pred & target).sum())
            tp += local_tp; fp += local_fp; fn += local_fn
            per_image_dice.append(2 * local_tp / max(1, 2 * local_tp + local_fp + local_fn))
        metrics = metrics_from_counts(tp, fp, fn)
        metrics["mean_image_dice"] = float(np.mean(per_image_dice))
        candidates.append((float(threshold), metrics))
    selected_threshold, selected_metrics = max(
        candidates, key=lambda item: (item[1]["mean_image_dice"], item[1]["micro_dice"], item[0]))
    fixed_threshold_metrics = next(item[1] for item in candidates if abs(item[0] - 0.5) < 1e-8)
    return {
        "loss": total_loss / max(1, count),
        "dice_at_0_5": fixed_threshold_metrics["micro_dice"],
        "mean_image_dice_at_0_5": fixed_threshold_metrics["mean_image_dice"],
        "selected_threshold": selected_threshold,
        "selected_metrics": selected_metrics,
    }


def run(args):
    seed_everything(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = PuneSegmentationDataset("train", augment=True)
    validation_set = PuneSegmentationDataset("validation", augment=False)

    train_groups = {row["duplicate_group_id"] for row in train_set.rows}
    val_groups = {row["duplicate_group_id"] for row in validation_set.rows}
    if train_groups & val_groups:
        raise ValueError("Duplicate groups cross train and validation manifests.")

    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, generator=loader_generator)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False,
                                   num_workers=0)

    output_dir = Path(args.output_dir) / args.variant
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_model.pt"
    history_path = output_dir / "training_history.json"
    evaluation_path = output_dir / "validation_evaluation.json"
    if best_path.exists() or history_path.exists() or evaluation_path.exists():
        raise FileExistsError(f"Experiment outputs already exist; choose a new output directory: {output_dir}")

    model = build_segmentation_model(args.variant).to(device)
    positive_weight = torch.tensor(args.positive_weight, device=device, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2)

    history = []
    best_score = -1.0
    best_epoch = 0
    stale = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        seen = 0
        train_tp = train_fp = train_fn = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = 0.5 * bce(logits, masks) + 0.5 * soft_dice_loss(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(images)
            seen += len(images)
            tp, fp, fn = batch_counts(logits.detach(), masks)
            train_tp += tp; train_fp += fp; train_fn += fn

        validation = validate(model, validation_loader, device, bce)
        train_metrics = metrics_from_counts(train_tp, train_fp, train_fn)
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(1, seen),
            "train_dice_at_0_5": train_metrics["micro_dice"],
            "train_pixel_precision_at_0_5": train_metrics["pixel_precision"],
            "train_pixel_recall_at_0_5": train_metrics["pixel_recall"],
            "validation_loss": validation["loss"],
            "validation_dice_at_0_5": validation["dice_at_0_5"],
            "validation_mean_image_dice_at_0_5": validation["mean_image_dice_at_0_5"],
            "validation_selected_threshold": validation["selected_threshold"],
            "validation_selected_metrics": validation["selected_metrics"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        score = validation["selected_metrics"]["mean_image_dice"]
        scheduler.step(score)
        print(json.dumps(record), flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "variant": args.variant,
                "architecture": f"TorchVision MobileNetV3-{args.variant.rsplit('_', 1)[-1].title()} encoder + custom U-Net decoder",
                "weights_pretrained": False,
                "epoch": epoch,
                "image_size": IMAGE_SIZE,
                "mask_target_threshold": 128,
                "probability_threshold": validation["selected_threshold"],
                "selection_metric": "validation mean-image Dice; threshold selected on validation only",
                "test_evaluated": False,
            }, best_path)
        else:
            stale += 1
        if epoch >= args.min_epochs and stale >= args.patience:
            break

    summary = {
        "experiment": "pune_footpath_mnv3_improvement_20261202",
        "variant": args.variant,
        "architecture": f"TorchVision MobileNetV3-{args.variant.rsplit('_', 1)[-1].title()} encoder + custom U-Net decoder",
        "weights_pretrained": False,
        "image_size": IMAGE_SIZE,
        "mask_target_threshold": 128,
        "train_samples": len(train_set),
        "validation_samples": len(validation_set),
        "test_samples_loaded": False,
        "test_evaluation_status": "not_evaluated_by_design",
        "best_epoch": best_epoch,
        "best_validation_mean_image_dice": best_score,
        "validation_threshold": torch.load(best_path, map_location="cpu", weights_only=False)["probability_threshold"],
        "best_validation_metrics": history[best_epoch - 1]["validation_selected_metrics"],
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "batch_size": args.batch_size,
        "epochs_completed": len(history),
        "seed": args.seed,
        "training_seconds": time.time() - started,
        "output_checkpoint": str(best_path),
        "limitations": [
            "Development experiment only; no held-out test evaluation was performed.",
            "Prepared Pune annotations have not completed independent reviewer adjudication.",
            "The dataset has no verified clean-path whole-image negatives and limited scene metadata.",
            "Random initialization was used; no pretrained weights were loaded or downloaded.",
        ],
    }
    evaluation_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("VALIDATION_EXPERIMENT_COMPLETE " + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("mobilenet_v3_small", "mobilenet_v3_large"), required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--positive-weight", type=float, default=5.0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
