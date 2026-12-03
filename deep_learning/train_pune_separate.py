"""Separate, from-scratch segmentation and severity experiments for Pune v2.

Uses the prepared group-aware manifests. Validation selects checkpoints and the
segmentation threshold; each selected model is evaluated on test exactly once.
"""
from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small

from footpath_multitask import (
    CLASS_NAMES, PREPARED, DATA_ROOT, FootpathMultiTaskNet,
    segmentation_metrics, classification_metrics, soft_dice_loss,
)

OUT = Path("deep_learning/outputs/pune_footpath_separate_v1")
SEED = 20261202


class AugmentedDataset(Dataset):
    def __init__(self, split: str, augment: bool):
        self.base = __import__("footpath_multitask").FootpathDataset(
            PREPARED / f"splits/{split}.csv", image_size=256, augment=False)
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, mask, severity, path = self.base[index]
        if self.augment:
            # Synchronized geometry preserves pixel labels; color changes touch RGB only.
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)
            if random.random() < 0.7:
                angle = random.uniform(-10.0, 10.0)
                image_pil = Image.fromarray(((image.permute(1, 2, 0).numpy() * .5 + .5) * 255).clip(0, 255).astype("uint8"))
                mask_pil = Image.fromarray((mask[0].numpy() * 255).astype("uint8"))
                image_pil = image_pil.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
                mask_pil = mask_pil.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
                image = torch.from_numpy((np.asarray(image_pil, dtype=np.float32) / 127.5 - 1).copy()).permute(2, 0, 1)
                mask = torch.from_numpy((np.asarray(mask_pil) >= 128).astype(np.float32).copy()).unsqueeze(0)
            if random.random() < 0.6:
                rgb = Image.fromarray(((image.permute(1, 2, 0).numpy() * .5 + .5) * 255).clip(0, 255).astype("uint8"))
                rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(.85, 1.15))
                rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(.85, 1.15))
                image = torch.from_numpy((np.asarray(rgb, dtype=np.float32) / 127.5 - 1).copy()).permute(2, 0, 1)
        return image, mask, severity, path


class SegmentationNet(nn.Module):
    def __init__(self):
        super().__init__()
        shared = FootpathMultiTaskNet()
        self.features = shared.features
        self.up32, self.up64 = shared.up32, shared.up64
        self.up128, self.up256, self.final_up = shared.up128, shared.up256, shared.final_up

    def forward(self, image):
        features = self.features
        x0 = features[0](image); x1 = features[1](x0); x2 = features[2](x1)
        x3 = features[3](x2); x4 = features[4](x3); x5 = features[5](x4)
        x6 = features[6](x5); x7 = features[7](x6); x8 = features[8](x7)
        x9 = features[9](x8); x10 = features[10](x9); x11 = features[11](x10)
        x12 = features[12](x11)
        x = self.up32(x12, x7); x = self.up64(x, x2)
        x = self.up128(x, x1); x = self.up256(x, x0)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.final_up(x)


class SeverityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = mobilenet_v3_small(weights=None).features
        self.head = nn.Sequential(nn.Linear(576, 128), nn.Hardswish(), nn.Dropout(.35), nn.Linear(128, 3))

    def forward(self, image):
        x = self.features(image)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


@torch.no_grad()
def infer_seg(model, loader, device, threshold=None):
    model.eval(); probs, targets = [], []
    for images, masks, _labels, _paths in loader:
        logits = model(images.to(device))
        probs.extend(torch.sigmoid(logits).cpu().numpy()[:, 0])
        targets.extend((masks >= .5).numpy()[:, 0])
    thresholds = np.arange(.1, .901, .025) if threshold is None else [threshold]
    candidates = [(float(t), segmentation_metrics([p >= t for p in probs], targets)) for t in thresholds]
    return max(candidates, key=lambda v: (v[1]["mean_image_dice"], v[1]["micro_dice"], v[0]))


@torch.no_grad()
def infer_sev(model, loader, device):
    model.eval(); truth, pred = [], []
    for images, _masks, labels, _paths in loader:
        pred.extend(model(images.to(device)).argmax(1).cpu().tolist()); truth.extend(labels.tolist())
    return classification_metrics(truth, pred), truth, pred


def main():
    seed_all()
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    tr = AugmentedDataset("train", True); va = AugmentedDataset("validation", False); te = AugmentedDataset("test", False)
    train_loader = DataLoader(tr, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(va, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(te, batch_size=8, shuffle=False, num_workers=0)
    counts = Counter(row["severity"] for row in tr.base.rows)
    sample_weights = torch.tensor([1.0 / counts[row["severity"]] for row in tr.base.rows], dtype=torch.double)
    balanced_loader = DataLoader(tr, batch_size=16,
        sampler=WeightedRandomSampler(sample_weights, len(tr), replacement=True), num_workers=0)
    histories = {}
    started = time.time()

    # Segmentation only: remove the competing severity objective.
    seed_all(); seg = SegmentationNet().to(device)
    optimizer = torch.optim.AdamW(seg.parameters(), lr=2e-4, weight_decay=2e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5., device=device))
    best = -1.; stale = 0; seg_path = OUT / "best_segmentation.pt"; seg_hist = []
    for epoch in range(1, 16):
        seg.train(); running = 0.; seen = 0
        for images, masks, _labels, _paths in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True); logits = seg(images)
            loss = .5 * bce(logits, masks) + .5 * soft_dice_loss(logits, masks)
            loss.backward(); nn.utils.clip_grad_norm_(seg.parameters(), 5.); optimizer.step()
            running += loss.item() * len(images); seen += len(images)
        threshold, metrics = infer_seg(seg, val_loader, device)
        score = metrics["mean_image_dice"]
        seg_hist.append({"epoch": epoch, "train_loss": running / seen, "validation_mean_image_dice": score,
                         "validation_micro_dice": metrics["micro_dice"], "validation_threshold": threshold})
        print(json.dumps({"task":"segmentation","epoch":epoch,"train_loss":running/seen,"val_mean_image_dice":score}), flush=True)
        if score > best:
            best, stale = score, 0
            torch.save({"model_state_dict":seg.state_dict(),"epoch":epoch,"threshold":threshold,"image_size":256,
                        "weights_pretrained":False}, seg_path)
        else: stale += 1
        if epoch >= 8 and stale >= 4: break
    histories["segmentation"] = seg_hist

    # Severity only: balanced sampling guarantees equal expected class exposure.
    seed_all(); cls = SeverityNet().to(device)
    optimizer = torch.optim.AdamW(cls.parameters(), lr=3e-4, weight_decay=5e-4)
    best = -1.; stale = 0; cls_path = OUT / "best_severity.pt"; cls_hist = []
    for epoch in range(1, 21):
        cls.train(); running = 0.; seen = 0
        for images, _masks, labels, _paths in balanced_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True); logits = cls(images)
            loss = F.cross_entropy(logits, labels, label_smoothing=.05)
            loss.backward(); nn.utils.clip_grad_norm_(cls.parameters(), 5.); optimizer.step()
            running += loss.item() * len(images); seen += len(images)
        metric, _truth, _pred = infer_sev(cls, val_loader, device)
        score = metric["macro_f1"]
        cls_hist.append({"epoch":epoch,"train_loss":running/seen,"validation_macro_f1":score,
                         "validation_balanced_accuracy":metric["balanced_accuracy"],
                         "validation_confusion_matrix":metric["confusion_matrix_true_rows_predicted_columns"]})
        print(json.dumps({"task":"severity","epoch":epoch,"train_loss":running/seen,"val_macro_f1":score,
                          "val_balanced_accuracy":metric["balanced_accuracy"]}), flush=True)
        if score > best:
            best, stale = score, 0
            torch.save({"model_state_dict":cls.state_dict(),"epoch":epoch,"image_size":256,"weights_pretrained":False}, cls_path)
        else: stale += 1
        if epoch >= 10 and stale >= 5: break
    histories["severity"] = cls_hist

    # Held-out test is accessed only now, after both validation selection loops.
    seg_ckpt = torch.load(seg_path, map_location=device, weights_only=False); seg.load_state_dict(seg_ckpt["model_state_dict"])
    seg_threshold, seg_test = infer_seg(seg, test_loader, device, seg_ckpt["threshold"])
    cls_ckpt = torch.load(cls_path, map_location=device, weights_only=False); cls.load_state_dict(cls_ckpt["model_state_dict"])
    cls_test, truth, pred = infer_sev(cls, test_loader, device)
    result = {
      "experiment":"pune_footpath_separate_v1", "architecture_segmentation":"MobileNetV3-Small encoder + U-Net decoder, trained separately from scratch",
      "architecture_severity":"MobileNetV3-Small image classifier, trained separately from scratch",
      "weights_pretrained":False,"image_size":256,"mask_target_threshold":128,
      "train_samples":len(tr),"validation_samples":len(va),"test_samples":len(te),
      "split_source":"prepared group-aware manifests; exact duplicate annotations excluded",
      "segmentation":{"best_epoch":seg_ckpt["epoch"],"validation_mean_image_dice":max(x["validation_mean_image_dice"] for x in seg_hist),
                      "validation_threshold":seg_ckpt["threshold"],"test_threshold":seg_threshold,"test_metrics":seg_test},
      "severity":{"best_epoch":cls_ckpt["epoch"],"validation_macro_f1":max(x["validation_macro_f1"] for x in cls_hist),
                   "test_metrics":cls_test,"test_prediction_counts":dict(Counter(CLASS_NAMES[p] for p in pred)),
                   "test_true_counts":dict(Counter(CLASS_NAMES[t] for t in truth))},
      "device":str(device),"cuda_available":torch.cuda.is_available(),"torch_version":torch.__version__,
      "torchvision_version":__import__("torchvision").__version__,"training_seconds":time.time()-started,
      "seed":SEED,"augmentation":"synchronized horizontal/vertical flips and +/-10 degree affine rotation with nearest-neighbor masks; RGB-only brightness/contrast; applied to training only",
      "severity_sampling":"WeightedRandomSampler with equal expected class exposure; validation/test unsampled",
      "limitations":["No capture/location metadata; scene-level independence cannot be guaranteed.","Small same-collection test set; metrics are exploratory.","No normal-footpath negatives.","Masks have sampled visual review only; annotations need independent expert adjudication."]}
    (OUT/"training_history.json").write_text(json.dumps(histories,indent=2)+"\n",encoding="utf-8")
    (OUT/"evaluation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("FINAL_EVALUATION "+json.dumps(result),flush=True)


if __name__ == "__main__": main()
