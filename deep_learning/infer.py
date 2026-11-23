"""Run MobileNetV2 infrastructure classification on a real image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def infer_image(image_path: str | Path, model_path: str | Path = "deep_learning/models/infrastructure.keras",
                classes_path: str | Path | None = None, top_k: int = 3) -> dict:
    image_path=Path(image_path); model_path=Path(model_path)
    if not image_path.is_file(): raise FileNotFoundError(f"Input image not found: {image_path}")
    if not model_path.is_file(): raise FileNotFoundError(f"Trained model not found: {model_path}. Train with deep_learning/train.py first.")
    classes_path=Path(classes_path) if classes_path else model_path.with_suffix(".classes.json")
    if not classes_path.is_file(): raise FileNotFoundError(f"Class mapping not found: {classes_path}")
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and NumPy are required for inference.") from exc
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError("TensorFlow is unavailable in this Python runtime; use the compatible TensorFlow environment.") from exc
    image=cv2.imread(str(image_path),cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f"OpenCV could not decode image: {image_path}")
    mapping=json.loads(classes_path.read_text(encoding="utf-8"))
    class_names=mapping.get("class_names")
    if not isinstance(class_names,list) or not class_names: raise ValueError("Class mapping JSON must contain a nonempty class_names list.")
    model=tf.keras.models.load_model(model_path,compile=False)
    height,width=model.input_shape[1:3]
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    resized=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA).astype("float32")
    scores=model.predict(np.expand_dims(resized,0),verbose=0)[0]
    if len(scores)!=len(class_names): raise ValueError("Model output count does not match the saved class mapping.")
    limit=max(1,min(int(top_k),len(class_names)))
    ranked=scores.argsort()[::-1][:limit]
    return {"image":str(image_path),"predicted_class":class_names[int(ranked[0])],
            "confidence":float(scores[ranked[0]]),"confidence_note":"Softmax score; not calibrated confidence or model accuracy.",
            "top_k":[{"class":class_names[int(i)],"score":float(scores[i])} for i in ranked],
            "model":str(model_path)}


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",help="Path to a real infrastructure image")
    parser.add_argument("--model",default="deep_learning/models/infrastructure.keras")
    parser.add_argument("--classes",default=None)
    parser.add_argument("--top-k",type=int,default=3)
    args=parser.parse_args(argv)
    try: result=infer_image(args.image,args.model,args.classes,args.top_k)
    except (FileNotFoundError,ValueError,RuntimeError) as exc: parser.error(str(exc))
    print(json.dumps(result,indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
