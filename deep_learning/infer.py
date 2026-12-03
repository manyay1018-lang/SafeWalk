#model inference = asking the training model to predict what it sees in a new image
"""Run multi-label MobileNetV2 infrastructure classification on a real image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from threading import Lock

from deep_learning.train import active_label_indices

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "infrastructure.keras"
_model = None
_model_classes: list[str] | None = None
_model_lock = Lock()


def _load_model(model_path: Path, classes_path: Path):
    global _model, _model_classes
    with _model_lock:
        if _model is None:
            if not model_path.is_file():
                raise FileNotFoundError(f"Infrastructure model is not trained yet: {model_path}")
            if not classes_path.is_file():
                raise FileNotFoundError(f"Model class mapping is missing: {classes_path}")
            try:
                import tensorflow as tf
            except Exception as exc:
                raise RuntimeError("TensorFlow is unavailable; install the pinned requirements in an approved Python runtime.") from exc
            mapping = json.loads(classes_path.read_text(encoding="utf-8"))
            classes = mapping.get("class_names")
            if mapping.get("output_type") != "multi_label_sigmoid" or not isinstance(classes, list) or not classes:
                raise ValueError("Class mapping must describe a multi_label_sigmoid model with class_names.")
            _model = tf.keras.models.load_model(model_path, compile=False)
            if _model.output_shape[-1] != len(classes):
                _model = None
                raise ValueError("Classifier output count does not match its saved class mapping.")
            _model_classes = classes
        return _model, _model_classes


def infer_image_bytes(image_bytes: bytes, model_path: str | Path = DEFAULT_MODEL,
                      classes_path: str | Path | None = None, threshold: float = 0.5, top_k: int = 3) -> dict:
    """Return visible-condition predictions, or a low-confidence abstention."""
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    model_path = Path(model_path)
    classes_path = Path(classes_path) if classes_path else model_path.with_suffix(".classes.json")
    model, class_names = _load_model(model_path, classes_path)
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and NumPy are required for infrastructure inference.") from exc
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid or unsupported image.")
    height, width = image.shape[:2]
    if width < 32 or height < 32:
        raise ValueError("Image dimensions must be at least 32 x 32.")
    if width * height > 25_000_000 or max(width, height) > 12_000:
        raise ValueError("Image dimensions exceed the supported inference limit.")
    input_height, input_width = model.input_shape[1:3]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_width, input_height), interpolation=cv2.INTER_AREA).astype("float32")
    scores = model.predict(np.expand_dims(resized, 0), verbose=0)[0]
    if len(scores) != len(class_names):
        raise ValueError("Model output count does not match the saved class mapping.")
    ranked = scores.argsort()[::-1]
    positive_indices = active_label_indices(scores, class_names, threshold)
    positive_indices.sort(key=lambda i: float(scores[i]), reverse=True)
    predictions = [{"class_name": class_names[i], "confidence": round(float(scores[i]), 4)} for i in positive_indices]
    limit = max(1, min(int(top_k), len(class_names)))
    candidates = [{"class_name": class_names[int(i)], "score": round(float(scores[i]), 4)} for i in ranked[:limit]]
    return {"status": "ok" if predictions else "low_confidence", "model": "SafeWalk MobileNetV2 multi-label",
            "image_width": width, "image_height": height, "threshold": threshold,
            "predictions": predictions, "top_candidates": candidates,
            "confidence_note": "Scores are uncalibrated model outputs, not probabilities of safety or verified findings.",
            "scope": "Visible infrastructure conditions only; this model does not assess personal safety, harassment or crime."}


def infer_image(image_path: str | Path, model_path: str | Path = DEFAULT_MODEL,
                classes_path: str | Path | None = None, top_k: int = 3, threshold: float = 0.5) -> dict:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    return infer_image_bytes(image_path.read_bytes(), model_path, classes_path, threshold, top_k)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to a real infrastructure image")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--classes", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args(argv)
    try:
        result = infer_image(args.image, args.model, args.classes, args.top_k, args.threshold)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
