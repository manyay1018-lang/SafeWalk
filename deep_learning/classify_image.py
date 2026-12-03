#image classification
"""Backward-compatible wrapper around the trained model inference pipeline."""
from deep_learning.infer import infer_image


def classify_image(image_path: str, model_path: str = "deep_learning/models/infrastructure.keras") -> dict:
    """Return class and softmax scores; raises a clear error if weights are absent."""
    return infer_image(image_path,model_path)
