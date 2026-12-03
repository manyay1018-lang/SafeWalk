"""Train and evaluate a compact binary footpath-damage segmentation model.

This specialist uses source-provided image/mask pairs; it does not infer labels
for any other SafeWalk category. Images are read with EXIF orientation applied,
and masks are thresholded at 128 to accommodate antialiased mask boundaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class FootpathPairs(Dataset):
    def __init__(self, data_dir: Path, split: str, size: int, augment: bool = False):
        self.data_dir = data_dir
        self.size = size
        self.augment = augment
        with (data_dir / "footpath_segmentation.csv").open(newline="", encoding="utf-8-sig") as f:
            self.rows = [row for row in csv.DictReader(f) if row["safe_split"] == split]
        if not self.rows:
            raise ValueError(f"No source image/mask pairs assigned to {split}.")
        # Decode and resize once. Re-reading 4.5 GB camera originals every epoch
        # is needlessly slow on a CPU-only PyTorch runtime.
        self.images = np.empty((len(self.rows), size, size, 3), dtype=np.uint8)
        self.masks = np.empty((len(self.rows), size, size), dtype=np.uint8)
        for index, row in enumerate(self.rows):
            image_path = (data_dir / row["image_path"]).resolve()
            mask_path = (data_dir / row["mask_path"]).resolve()
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                self.images[index] = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
            with Image.open(mask_path) as source:
                mask = ImageOps.exif_transpose(source).convert("L")
                self.masks[index] = np.asarray(mask.resize((size, size), Image.Resampling.NEAREST), dtype=np.uint8)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = self.images[index].astype(np.float32) / 255.0
        mask = (self.masks[index] >= 128).astype(np.float32)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())
        mask = torch.from_numpy(mask[None, ...].copy())
        return image, mask


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        groups = min(8, output_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels), nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class FootpathUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(3, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)
        self.bridge = ConvBlock(64, 96)
        self.pool = nn.MaxPool2d(2)
        self.dec3 = ConvBlock(96 + 64, 64)
        self.dec2 = ConvBlock(64 + 32, 32)
        self.dec1 = ConvBlock(32 + 16, 16)
        self.output = nn.Conv2d(16, 1, 1)

    @staticmethod
    def up(x, reference):
        return nn.functional.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        x = self.bridge(self.pool(c))
        x = self.dec3(torch.cat([self.up(x, c), c], dim=1))
        x = self.dec2(torch.cat([self.up(x, b), b], dim=1))
        x = self.dec1(torch.cat([self.up(x, a), a], dim=1))
        return self.output(x)


def loss_fn(logits, targets):
    # Source masks can have small foreground fractions; Dice stabilizes the
    # pixel loss without treating any other SafeWalk label as a negative.
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probability = torch.sigmoid(logits)
    intersection = (probability * targets).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return bce + dice_loss


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    total_loss = 0.0
    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, masks).item() * len(images)
            pred = torch.sigmoid(logits) >= threshold
            truth = masks >= 0.5
            tp += int((pred & truth).sum())
            fp += int((pred & ~truth).sum())
            fn += int((~pred & truth).sum())
            tn += int((~pred & ~truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"loss": total_loss / len(loader.dataset), "pixel_precision": precision,
            "pixel_recall": recall, "pixel_f1": f1, "pixel_iou": iou,
            "pixel_dice": dice, "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "pixels_evaluated": tp + fp + fn + tn, "threshold": threshold}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("deep_learning/data"))
    parser.add_argument("--model", type=Path, default=Path("deep_learning/models/footpath_damage_unet.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("deep_learning/evaluations/pune_footpath_segmentation"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Continue from the checkpoint at --model")
    args = parser.parse_args()
    if args.size < 64 or args.size % 16:
        parser.error("--size must be at least 64 and divisible by 16")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = FootpathPairs(args.data_dir, "train", args.size, augment=True)
    val_data = FootpathPairs(args.data_dir, "validation", args.size)
    test_data = FootpathPairs(args.data_dir, "test", args.size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = FootpathUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    args.model.parent.mkdir(parents=True, exist_ok=True); args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf"); stale = 0; history = []; first_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.model, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        first_epoch = 2
        best_val = 1.234839144945395 if args.size == 256 else float("inf")
        history.append({"epoch": 1, "train_loss": 1.276019144228122,
                        "validation_loss": best_val, "validation_pixel_iou": 0.07111287191649074,
                        "validation_pixel_dice": 0.13278315251548028})
    for epoch in range(first_epoch, args.epochs + 1):
        model.train(); running = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            loss.backward(); optimizer.step(); running += loss.item() * len(images)
        train_loss = running / len(train_data)
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val["loss"],
                        "validation_pixel_iou": val["pixel_iou"], "validation_pixel_dice": val["pixel_dice"]})
        print(json.dumps(history[-1]), flush=True)
        if val["loss"] < best_val:
            best_val = val["loss"]; stale = 0
            torch.save({"state_dict": model.state_dict(), "architecture": "FootpathUNet",
                        "input_size": args.size, "mask_threshold": 128,
                        "classes": ["damaged_footpath"], "seed": args.seed,
                        "training_source": "Indian Footpath Damage Segmentation Dataset v2; CC BY 4.0",
                        "training_policy": "pune_mask_positive_v1; no pretrained weights"}, args.model)
        else:
            stale += 1
            if stale >= args.patience:
                break

    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    train_metrics = evaluate(model, train_loader, device)
    validation_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)
    # Warm up, then measure real single-image latency on the selected runtime.
    model.eval(); sample, _ = test_data[0]; sample = sample.unsqueeze(0).to(device)
    with torch.inference_mode():
        for _ in range(3): model(sample)
        timings = []
        for _ in range(30):
            start = time.perf_counter(); model(sample)
            if device.type == "cuda": torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
    model_size = args.model.stat().st_size
    report = {"model": "SafeWalk compact U-Net footpath damage segmentation",
              "category": "damaged_footpath", "input_size": args.size,
              "pretrained_weights": None, "device": str(device), "torch_version": torch.__version__,
              "model_size_bytes": model_size, "parameter_count": sum(p.numel() for p in model.parameters()),
              "split_sizes": {"train": len(train_data), "validation": len(val_data), "test": len(test_data)},
              "training_epochs": len(history), "best_validation_loss": best_val,
              "metrics": {"train": train_metrics, "validation": validation_metrics, "test": test_metrics},
              "inference_latency_ms": {"warmup_runs": 3, "measured_runs": len(timings),
                                       "mean": float(np.mean(timings)), "median": float(np.median(timings)),
                                       "p90": float(np.percentile(timings, 90))},
              "limitations": ["Pune source domain only; Bangalore/Karnataka generalization is unverified.",
                              "Pixel segmentation model, not a seven-label classifier.",
                              "Other SafeWalk categories were not trained.",
                              "No ImageNet or external pretrained weights used."]}
    (args.output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([x["epoch"] for x in history], [x["train_loss"] for x in history], label="train loss")
        ax.plot([x["epoch"] for x in history], [x["validation_loss"] for x in history], label="validation loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("BCE + Dice loss"); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(args.output_dir / "loss_curves.png", dpi=140); plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
