"""Opt-in inference for the isolated, validation-only Pune experiment."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    from .pune_segmentation_models import build_segmentation_model
except ImportError:  # Support direct script invocation in local experiments.
    from pune_segmentation_models import build_segmentation_model

OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "pune_footpath_mnv3_improvement_20261202"
CHECKPOINT_CANDIDATES = (
    OUTPUT_ROOT / "mobilenet_v3_large" / "best_model.pt",
    OUTPUT_ROOT / "mobilenet_v3_small" / "best_model.pt",
)
EXPERIMENTAL_WARNING = (
    "Experimental footpath segmentation only. The highlighted region is an unverified model output, "
    "not a confirmed damage finding, engineering assessment, severity estimate, or personal-safety assessment."
)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_load_lock = Lock()
_model = None
_checkpoint_metadata = None
_model_device = "cpu"


def _selected_checkpoint() -> Path | None:
    for path in CHECKPOINT_CANDIDATES:
        if path.is_file():
            return path
    return None


def experimental_footpath_status() -> dict:
    checkpoint = _selected_checkpoint()
    if checkpoint is None:
        return {
            "status": "not_trained",
            "model": None,
            "detail": "No new Pune segmentation checkpoint is available.",
            "experimental_endpoint": "/api/experimental/footpath-segmentation",
        }
    evaluation_path = checkpoint.parent / "validation_evaluation.json"
    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        score = evaluation.get("best_validation_mean_image_dice")
    except (OSError, json.JSONDecodeError):
        score = None
    return {
        "status": "experimental",
        "model": checkpoint.stem,
        "validation_mean_image_dice": score,
        "detail": EXPERIMENTAL_WARNING,
        "experimental_endpoint": "/api/experimental/footpath-segmentation",
    }


def _load_model():
    global _model, _checkpoint_metadata, _model_device
    with _load_lock:
        checkpoint_path = _selected_checkpoint()
        if checkpoint_path is None:
            raise FileNotFoundError("No Pune experimental segmentation checkpoint exists.")
        if _model is not None and _checkpoint_metadata.get("checkpoint_path") == str(checkpoint_path):
            return _model, _checkpoint_metadata, _model_device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            variant = checkpoint["variant"]
            model = build_segmentation_model(variant).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
        except Exception as exc:
            raise RuntimeError("The Pune experimental checkpoint could not be loaded.") from exc
        _model = model
        _checkpoint_metadata = {
            "checkpoint_path": str(checkpoint_path),
            "variant": variant,
            "architecture": checkpoint.get("architecture", "Pune segmentation experiment"),
            "image_size": int(checkpoint.get("image_size", 256)),
            "probability_threshold": float(checkpoint["probability_threshold"]),
            "epoch": int(checkpoint.get("epoch", 0)),
            "weights_pretrained": bool(checkpoint.get("weights_pretrained", False)),
        }
        _model_device = str(device)
        return _model, _checkpoint_metadata, _model_device


def infer_footpath_experimental(image_bytes: bytes) -> dict:
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be smaller than 10 MB.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except Exception as exc:
        raise ValueError("Invalid or unsupported image.") from exc
    width, height = image.size
    if width < 32 or height < 32:
        raise ValueError("Image dimensions must be at least 32 x 32.")
    if width * height > MAX_IMAGE_PIXELS or max(width, height) > 12_000:
        raise ValueError("Image dimensions exceed the supported inference limit.")

    model, metadata, device = _load_model()
    input_size = metadata["image_size"]
    scale = min(input_size / width, input_size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    letterboxed = Image.new("RGB", (input_size, input_size), (0, 0, 0))
    left = (input_size - resized_width) // 2
    top = (input_size - resized_height) // 2
    letterboxed.paste(resized, (left, top))
    array = np.asarray(letterboxed, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(((array - 0.5) / 0.5).copy()).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        logits = model(tensor.to(device))
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    binary = (probability >= metadata["probability_threshold"]).astype(np.uint8) * 255
    content = Image.fromarray(binary, mode="L").crop(
        (left, top, left + resized_width, top + resized_height))
    restored = content.resize((width, height), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    restored.save(buffer, format="PNG")
    return {
        "success": True,
        "status": "experimental",
        "model": metadata["architecture"],
        "model_variant": metadata["variant"],
        "model_epoch": metadata["epoch"],
        "device": device,
        "image_width": width,
        "image_height": height,
        "probability_threshold": metadata["probability_threshold"],
        "predicted_mask_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "warning": EXPERIMENTAL_WARNING,
    }
