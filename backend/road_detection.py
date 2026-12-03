"""YOLO-based road damage detection for SafeWalk."""

from pathlib import Path
from threading import Lock


# Model location
MODEL_PATH = Path(__file__).resolve().parent / "models" / "safewalk_best.pt"

# Detection settings
CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640
MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

# Resolve the optional PyTorch device only when inference is requested.
DEVICE = "auto"
MODEL_UNAVAILABLE_MESSAGE = "Road-damage detection is temporarily unavailable because the model checkpoint is missing or could not be loaded."

# Load model once and reuse it
_model = None
_model_lock = Lock()


def get_model():
    """Load the trained YOLO model only once."""
    global _model

    with _model_lock:
        if _model is None:
            if not MODEL_PATH.is_file():
                raise RuntimeError(MODEL_UNAVAILABLE_MESSAGE)
            try:
                import torch
                from ultralytics import YOLO
            except Exception as exc:
                raise RuntimeError(
                    "Road-damage detection dependencies could not be loaded."
                ) from exc
            try:
                _model = YOLO(str(MODEL_PATH))
            except Exception as exc:
                raise RuntimeError(MODEL_UNAVAILABLE_MESSAGE) from exc

        return _model


def detect_road_damage(image_bytes: bytes) -> dict:
    """Detect road damage from uploaded image bytes."""

    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("Image must be smaller than 10 MB.")

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Road image decoding dependencies are unavailable."
        ) from exc

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)

    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid or unsupported image.")

    height, width = image.shape[:2]

    if width < 32 or height < 32:
        raise ValueError("Image dimensions must be at least 32 × 32.")
    if width * height > MAX_IMAGE_PIXELS or max(width, height) > 12_000:
        raise ValueError("Image dimensions exceed the supported inference limit.")

    model = get_model()
    device = "cpu"
    try:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        pass

    global DEVICE
    DEVICE = device

    with _model_lock:
        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device=DEVICE,
            verbose=False,
        )

    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            x1, y1, x2, y2 = (
                float(value)
                for value in box.xyxy[0].tolist()
            )

            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(confidence, 4),
                "bounding_box": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                },
            })

    return {
        "success": True,
        "model": "SafeWalk YOLO11n",
        "device": str(DEVICE),
        "scope": "Identifies visible Longitudinal, Transverse, Alligator, and Pothole road-damage categories only; it cannot assess crime, harassment, or overall personal safety.",
        "image_width": width,
        "image_height": height,
        "total_detections": len(detections),
        "detections": detections,
    }
