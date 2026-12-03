#Image preprocessing for training:
"""Dedicated multitask footpath model and deterministic training/evaluation runner."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v3_small

DATA_ROOT = Path("deep_learning/data/processed/indian_footpath_damage")
PREPARED = DATA_ROOT / "prepared"
CLASS_NAMES = ["low", "medium", "high"]
SEED = 20261202


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def letterbox(image: Image.Image, mask: Image.Image, size: int) -> tuple[Image.Image, Image.Image]:
    scale = min(size / image.width, size / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    mask = mask.resize((width, height), Image.Resampling.NEAREST)
    canvas_image = Image.new("RGB", (size, size), (0, 0, 0))
    canvas_mask = Image.new("L", (size, size), 0)
    x = (size - width) // 2
    y = (size - height) // 2
    canvas_image.paste(image, (x, y))
    canvas_mask.paste(mask, (x, y))
    return canvas_image, canvas_mask


class FootpathDataset(Dataset):
    def __init__(self, manifest: Path, data_root: Path = DATA_ROOT, image_size: int = 512, augment: bool = False):
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        self.data_root = data_root
        self.image_size = image_size
        self.augment = augment
        cache_index = PREPARED / "cache/cache_index.csv"
        self.cache_paths = {}
        if cache_index.is_file():
            with cache_index.open(newline="", encoding="utf-8-sig") as stream:
                self.cache_paths = {row["image_path"]: (row["cache_image_path"], row["cache_mask_path"])
                                    for row in csv.DictReader(stream)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.data_root / row["image_path"]
        mask_path = self.data_root / row["mask_path"]
        if row["image_path"] in self.cache_paths:
            cached_image, cached_mask = self.cache_paths[row["image_path"]]
            image_path = self.data_root / cached_image
            mask_path = self.data_root / cached_mask
        # MPO frame 0 is the sole source image with a matching mask and severity row.
        with Image.open(image_path) as source_image:
            source_image.seek(0)
            image = ImageOps.exif_transpose(source_image).convert("RGB")
        # PIL determines PNG/JPEG from the file signature, regardless of the .png suffix.
        with Image.open(mask_path) as source_mask:
            mask = ImageOps.exif_transpose(source_mask).convert("L")
        if image.size != mask.size:
            raise ValueError(f"Image/mask size mismatch after EXIF orientation for {image_path}: {image.size} vs {mask.size}")
        image, mask = letterbox(image, mask, self.image_size)
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - 0.5) / 0.5
        mask_array = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        image_tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0)
        severity = CLASS_NAMES.index(row["severity"])
        return image_tensor, mask_tensor, torch.tensor(severity, dtype=torch.long), row["image_path"]


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(in_channels + skip_channels, out_channels),
            ConvNormAct(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((x, skip), dim=1))


class FootpathMultiTaskNet(nn.Module):
    """MobileNetV3-Small encoder initialized from random weights; no pretrained files are loaded."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = mobilenet_v3_small(weights=None).features
        self.up32 = UpBlock(576, 48, 128)
        self.up64 = UpBlock(128, 24, 96)
        self.up128 = UpBlock(96, 16, 64)
        self.up256 = UpBlock(64, 16, 48)
        self.final_up = nn.Sequential(ConvNormAct(48, 32), nn.Conv2d(32, 1, 1))
        self.severity_head = nn.Sequential(
            nn.Linear(576, 128), nn.Hardswish(inplace=True), nn.Dropout(0.25), nn.Linear(128, num_classes)
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = self.features[0](image)           # 16 channels, 1/2
        x1 = self.features[1](x0)              # 16 channels, 1/4
        x2 = self.features[2](x1)              # 24 channels, 1/8
        x3 = self.features[3](x2)
        x4 = self.features[4](x3)              # 40 channels, 1/16
        x5 = self.features[5](x4)
        x6 = self.features[6](x5)
        x7 = self.features[7](x6)              # 48 channels, 1/16
        x8 = self.features[8](x7)
        x9 = self.features[9](x8)              # 96 channels, 1/32
        x10 = self.features[10](x9)
        x11 = self.features[11](x10)
        x12 = self.features[12](x11)           # 576 channels, 1/32
        severity = self.severity_head(F.adaptive_avg_pool2d(x12, 1).flatten(1))
        x = self.up32(x12, x7)
        x = self.up64(x, x2)
        x = self.up128(x, x1)
        x = self.up256(x, x0)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        mask_logits = self.final_up(x)
        return mask_logits, severity


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dims = (1, 2, 3)
    numerator = 2 * (probabilities * target).sum(dim=dims) + 1.0
    denominator = probabilities.sum(dim=dims) + target.sum(dim=dims) + 1.0
    return (1 - numerator / denominator).mean()


def segmentation_metrics(predictions: list[np.ndarray], targets: list[np.ndarray]) -> dict:
    tp = fp = fn = 0
    dices, ious = [], []
    for predicted, target in zip(predictions, targets):
        pred = predicted.astype(bool)
        truth = target.astype(bool)
        local_tp = int((pred & truth).sum())
        local_fp = int((pred & ~truth).sum())
        local_fn = int((~pred & truth).sum())
        tp += local_tp
        fp += local_fp
        fn += local_fn
        dices.append((2 * local_tp / max(1, 2 * local_tp + local_fp + local_fn)))
        ious.append(local_tp / max(1, local_tp + local_fp + local_fn))
    return {"pixel_precision": tp / max(1, tp + fp), "pixel_recall": tp / max(1, tp + fn),
            "micro_dice": 2 * tp / max(1, 2 * tp + fp + fn), "micro_iou": tp / max(1, tp + fp + fn),
            "mean_image_dice": float(np.mean(dices)), "mean_image_iou": float(np.mean(ious)),
            "tp": tp, "fp": fp, "fn": fn}


def classification_metrics(targets: list[int], predictions: list[int]) -> dict:
    matrix = np.zeros((3, 3), dtype=np.int64)
    for truth, predicted in zip(targets, predictions):
        matrix[truth, predicted] += 1
    per_class_f1, recalls = [], []
    for index in range(3):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        recalls.append(float(tp / max(1, tp + fn)))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        per_class_f1.append(float(2 * precision * recall / max(1e-12, precision + recall)))
    return {"accuracy": float(np.trace(matrix) / max(1, matrix.sum())),
            "balanced_accuracy": float(np.mean(recalls)), "macro_f1": float(np.mean(per_class_f1)),
            "per_class_recall": {CLASS_NAMES[i]: recalls[i] for i in range(3)},
            "per_class_f1": {CLASS_NAMES[i]: per_class_f1[i] for i in range(3)},
            "confusion_matrix_true_rows_predicted_columns": matrix.tolist(), "class_names": CLASS_NAMES}


@torch.no_grad()
def evaluate(model, loader, device, mask_loss_fn, class_loss_fn, probability_threshold: float | None = 0.5):
    model.eval()
    total_loss = 0.0
    count = 0
    seg_probabilities, seg_targets = [], []
    severity_targets, severity_predictions = [], []
    for images, masks, severities, _paths in loader:
        images = images.to(device)
        masks = masks.to(device)
        severities = severities.to(device)
        mask_logits, class_logits = model(images)
        loss = 0.5 * mask_loss_fn(mask_logits, masks) + 0.5 * soft_dice_loss(mask_logits, masks) + class_loss_fn(class_logits, severities)
        total_loss += float(loss.item()) * len(images)
        count += len(images)
        seg_probabilities.extend(torch.sigmoid(mask_logits).cpu().numpy()[:, 0])
        seg_targets.extend((masks >= 0.5).cpu().numpy()[:, 0])
        severity_predictions.extend(class_logits.argmax(1).cpu().tolist())
        severity_targets.extend(severities.cpu().tolist())
    thresholds = ([round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
                  if probability_threshold is None else [probability_threshold])
    threshold_metrics = [(threshold, segmentation_metrics(
        [probability >= threshold for probability in seg_probabilities], seg_targets)) for threshold in thresholds]
    selected_threshold, segmentation = max(threshold_metrics, key=lambda item: (
        item[1]["mean_image_dice"], item[1]["micro_dice"], item[0]))
    classification = classification_metrics(severity_targets, severity_predictions)
    return {"loss": total_loss / max(1, count), "segmentation": segmentation,
            "severity": classification, "probability_threshold": selected_threshold}


def train(args):
    readiness_path = Path(args.readiness)
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    if not readiness.get("ready_for_training"):
        raise SystemExit(f"Readiness report blocks training: {readiness.get('blocking_reasons', [])}")
    seed_everything(args.seed)
    available_ram = None
    try:
        import psutil
        available_ram = psutil.virtual_memory().available
    except ImportError:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_mem = torch.cuda.get_device_properties(0).total_memory
        if gpu_mem < 4 * 1024**3:
            raise SystemExit("GPU memory is below the configured 4 GiB minimum; refusing GPU training.")
    elif available_ram is not None and available_ram < 2 * 1024**3:
        raise SystemExit("Available RAM is below 2 GiB; refusing CPU training.")
    torch.set_num_threads(max(1, min(args.cpu_threads, os.cpu_count() or 1)))

    train_set = FootpathDataset(PREPARED / "splits/train.csv", image_size=args.image_size, augment=True)
    validation_set = FootpathDataset(PREPARED / "splits/validation.csv", image_size=args.image_size)
    test_set = FootpathDataset(PREPARED / "splits/test.csv", image_size=args.image_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    train_labels = Counter(row["severity"] for row in train_set.rows)
    weights = torch.tensor([len(train_set) / (3 * train_labels[label]) for label in CLASS_NAMES], dtype=torch.float32, device=device)
    model = FootpathMultiTaskNet().to(device)
    total_parameters = sum(p.numel() for p in model.parameters())
    mask_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.mask_positive_weight, dtype=torch.float32, device=device))
    class_loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best_multitask_footpath.pt"
    history = []
    best_score = -math.inf
    best_epoch = 0
    stale_epochs = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        samples = 0
        for images, masks, severities, _paths in train_loader:
            images, masks, severities = images.to(device), masks.to(device), severities.to(device)
            optimizer.zero_grad(set_to_none=True)
            mask_logits, class_logits = model(images)
            loss = 0.5 * mask_loss_fn(mask_logits, masks) + 0.5 * soft_dice_loss(mask_logits, masks) + class_loss_fn(class_logits, severities)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(images)
            samples += len(images)
        val = evaluate(model, validation_loader, device, mask_loss_fn, class_loss_fn, probability_threshold=None)
        score = 0.5 * val["segmentation"]["mean_image_dice"] + 0.5 * val["severity"]["macro_f1"]
        scheduler.step(score)
        record = {"epoch": epoch, "train_loss": epoch_loss / max(1, samples),
                  "validation": val, "selection_score": score,
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(record)
        print(json.dumps({"epoch": epoch, "train_loss": record["train_loss"],
            "val_mean_image_dice": val["segmentation"]["mean_image_dice"],
            "val_macro_f1": val["severity"]["macro_f1"], "selection_score": score,
            "lr": optimizer.param_groups[0]["lr"]}), flush=True)
        if score > best_score:
            best_score, best_epoch, stale_epochs = score, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "selection_score": score, "class_names": CLASS_NAMES,
                        "image_size": args.image_size,
                        "probability_threshold": val["probability_threshold"],
                        "mask_target_threshold": 128,
                        "architecture": "torchvision MobileNetV3-Small encoder + custom U-Net decoder; random initialization",
                        "weights_pretrained": False}, best_path)
        else:
            stale_epochs += 1
        if epoch >= args.min_epochs and stale_epochs >= args.patience:
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = evaluate(model, test_loader, device, mask_loss_fn, class_loss_fn,
                    probability_threshold=checkpoint.get("probability_threshold", 0.5))
    result = {"model": "Pune footpath damage segmentation + severity multitask model",
        "architecture": checkpoint["architecture"], "weights_pretrained": False,
        "class_names": CLASS_NAMES, "image_size": args.image_size, "mask_target_threshold": 128,
        "prediction_probability_threshold": checkpoint.get("probability_threshold", 0.5),
        "mask_positive_weight": args.mask_positive_weight,
        "selection": "validation-tuned probability threshold maximizing mean-image Dice then micro Dice; best checkpoint maximizes mean-image Dice and severity macro-F1 average",
        "best_epoch": best_epoch, "best_validation_score": best_score,
        "test_metrics": test, "train_samples": len(train_set),
        "validation_samples": len(validation_set), "test_samples": len(test_set),
        "excluded_samples": len(json.loads((PREPARED / "quality_resolution.json").read_text(encoding="utf-8"))["excluded_samples"]),
        "parameters": total_parameters, "device": str(device),
        "available_ram_at_start_bytes": available_ram, "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__, "torchvision_version": __import__("torchvision").__version__,
        "batch_size": args.batch_size, "epochs_requested": args.epochs,
        "epochs_completed": len(history), "seed": args.seed,
        "training_seconds": time.time() - started,
        "attribution": "Chakurkar et al. (2025), Indian Footpath Damage Segmentation Dataset v2, Zenodo DOI 10.5281/zenodo.17154852, CC BY 4.0; changes: EXIF transpose, 256x256 aspect-preserving letterbox, threshold-128 masks, exact duplicate groups excluded, near-duplicate groups split together.",
        "limitations": ["No location/capture-burst metadata; scene-level independence cannot be guaranteed.",
                        "Test set is small and comes from the same Pune collection; metrics are exploratory.",
                        "No normal-footpath negatives; model estimates only the supplied damaged-footpath segmentation and 3-way severity tasks.",
                        "Sampled mask review does not replace independent civil-engineering annotation adjudication."]}
    (run_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (run_dir / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("FINAL_EVALUATION " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readiness", default=str(PREPARED / "readiness_report.json"))
    parser.add_argument("--output-dir", default="deep_learning/outputs/pune_footpath_multitask")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--mask-positive-weight", type=float, default=5.0)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
