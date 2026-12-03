"""Optional inference wrapper for the Pune-only footpath segmentation model."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

DEFAULT_MODEL = Path("deep_learning/models/footpath_damage_unet.pt")
_MODEL = None
_MODEL_PATH = None
_INPUT_SIZE = None
_LOCK = Lock()


def infer_footpath_damage_bytes(image_bytes: bytes, model_path: str | Path = DEFAULT_MODEL) -> dict:
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    model_path = Path(model_path)
    if not model_path.is_file():
        return {"status": "not_trained", "category": "damaged_footpath",
                "detail": "No evaluated footpath segmentation checkpoint is available."}
    try:
        import cv2
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        from deep_learning.train_footpath_segmenter import FootpathUNet
    except Exception as exc:
        raise RuntimeError("Footpath segmentation runtime is unavailable.") from exc

    global _MODEL, _MODEL_PATH, _INPUT_SIZE
    with _LOCK:
        if _MODEL is None or _MODEL_PATH != model_path.resolve():
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            model = FootpathUNet()
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            _MODEL, _MODEL_PATH = model, model_path.resolve()
            _INPUT_SIZE = int(checkpoint["input_size"])
    data = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid or unsupported image.")
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    size = _INPUT_SIZE
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.inference_mode():
        scores = torch.sigmoid(_MODEL(tensor))[0, 0].numpy()
    candidate = scores >= 0.5
    return {
        "status": "research_only",
        "category": "damaged_footpath",
        "model": "SafeWalk Pune footpath-damage U-Net",
        "image_width": width,
        "image_height": height,
        "candidate_mask_fraction": round(float(candidate.mean()), 5),
        "mean_mask_score": round(float(scores.mean()), 5),
        "threshold": 0.5,
        "confidence_note": "Pixel scores are uncalibrated. Candidate mask fraction is not a physical area measurement.",
        "scope_note": "Trained on Pune footpath masks; Bangalore/general street-image performance is unverified. Human review required.",
        "personal_safety_note": "This image model describes a visible infrastructure condition only; it does not assess crime or overall personal safety.",
    }
