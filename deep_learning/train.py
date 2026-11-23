"""Reproducible MobileNetV2 transfer-learning trainer for labelled images.

Expected dataset layout (class folder names become the model labels):
  deep_learning/data/{train,validation,test}/<class_name>/*.{jpg,png,...}

No data is generated or downloaded by this script. TensorFlow's ImageNet
weights may be downloaded by Keras the first time unless already cached.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

DEFAULT_DATA = Path("deep_learning/data")
DEFAULT_MODEL = Path("deep_learning/models/infrastructure.keras")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def image_counts(split_path: Path) -> dict[str, int]:
    if not split_path.is_dir():
        return {}
    return {
        class_dir.name: sum(1 for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        for class_dir in split_path.iterdir()
        if class_dir.is_dir()
    }


def validate_dataset(data_dir: Path) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Validate explicit train/validation/test class folders without moving files."""
    counts = {split: image_counts(data_dir / split) for split in ("train", "validation", "test")}
    missing = [split for split, values in counts.items() if not values]
    if missing:
        raise ValueError(
            f"Missing labeled image split(s): {', '.join(missing)} under {data_dir}. "
            "Add real labeled images in class subfolders; this project will not create sample training images."
        )
    classes = sorted(counts["train"])
    if len(classes) < 2:
        raise ValueError("Image classification requires at least two labeled class folders in train/.")
    expected = set(classes)
    issues=[]
    for split, values in counts.items():
        if set(values) != expected:
            issues.append(f"{split} classes={sorted(values)}")
        empty=[name for name,n in values.items() if n < 1]
        if empty:
            issues.append(f"{split} has no supported images for {empty}")
    if issues:
        raise ValueError("Train/validation/test class folders must match and be nonempty: " + "; ".join(issues))
    return classes, counts


def tensorflow_or_error():
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not be imported by this Python runtime. TensorFlow 2.18.1 is a CPython 3.11 wheel in "
            "the existing .venv; use its compatible Python 3.9–3.12 interpreter (Python 3.11 is recommended)."
        ) from exc
    return tf


def build_model(tf, class_count: int, weights: str = "imagenet", image_size: int = 224):
    inputs=tf.keras.Input(shape=(image_size,image_size,3),name="rgb_image_0_255")
    x=tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
    ],name="train_only_augmentation")(inputs)
    x=tf.keras.layers.Rescaling(1.0/127.5,offset=-1.0,name="mobilenetv2_preprocess")(x)
    base=tf.keras.applications.MobileNetV2(
        input_shape=(image_size,image_size,3),include_top=False,
        weights=None if weights.lower()=="none" else "imagenet")
    base.trainable=False
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(0.25)(x)
    outputs=tf.keras.layers.Dense(class_count,activation="softmax",name="class_probabilities")(x)
    model=tf.keras.Model(inputs,outputs,name="safewalk_mobilenetv2_transfer")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model,base


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]) -> dict:
    if len(y_true)!=len(y_pred): raise ValueError("y_true and y_pred must have the same number of labels.")
    if not class_names: raise ValueError("At least one class name is required to build a classification report.")
    n=len(class_names)
    matrix=[[0 for _ in range(n)] for _ in range(n)]
    for true,pred in zip(y_true,y_pred):
        matrix[int(true)][int(pred)]+=1
    per_class={}
    f1s=[]
    for i,name in enumerate(class_names):
        tp=matrix[i][i]
        support=sum(matrix[i])
        predicted=sum(matrix[row][i] for row in range(n))
        precision=tp/predicted if predicted else 0.0
        recall=tp/support if support else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        per_class[name]={"precision":precision,"recall":recall,"f1-score":f1,"support":support}
        f1s.append(f1)
    total=sum(sum(row) for row in matrix)
    correct=sum(matrix[i][i] for i in range(n))
    return {"accuracy":correct/total if total else 0.0,"macro_avg":{
                "precision":sum(x["precision"] for x in per_class.values())/n,
                "recall":sum(x["recall"] for x in per_class.values())/n,
                "f1-score":sum(f1s)/n,"support":total},
            "per_class":per_class,"confusion_matrix":matrix,"class_names":list(class_names),"test_samples":total}


def save_evaluation(output_dir: Path, metrics: dict) -> None:
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"classification_report.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    with (output_dir/"confusion_matrix.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream); writer.writerow(["true/predicted",*metrics["class_names"]])
        for name,row in zip(metrics["class_names"],metrics["confusion_matrix"]): writer.writerow([name,*row])
    lines=[f"Test accuracy: {metrics['accuracy']:.4f}","",f"{'class':24} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>9}"]
    for name,values in metrics["per_class"].items():
        lines.append(f"{name:24} {values['precision']:10.4f} {values['recall']:10.4f} {values['f1-score']:10.4f} {values['support']:9d}")
    lines.append(f"{'macro avg':24} {metrics['macro_avg']['precision']:10.4f} {metrics['macro_avg']['recall']:10.4f} {metrics['macro_avg']['f1-score']:10.4f} {metrics['test_samples']:9d}")
    (output_dir/"classification_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def train(args) -> dict:
    data_dir=Path(args.data_dir)
    classes,counts=validate_dataset(data_dir)
    model_path=Path(args.model)
    classes_path=model_path.with_suffix(".classes.json")
    metadata_path=model_path.with_suffix(".training.json")
    if not args.overwrite and any(path.exists() for path in (model_path,classes_path,metadata_path)):
        raise FileExistsError(f"Model output already exists under {model_path.parent}; choose another --model or pass --overwrite.")

    tf=tensorflow_or_error()
    tf.keras.utils.set_random_seed(args.seed)
    image_size=args.image_size
    common={"labels":"inferred","label_mode":"int","class_names":classes,
            "image_size":(image_size,image_size),"batch_size":args.batch_size}
    train_ds=tf.keras.utils.image_dataset_from_directory(data_dir/"train",shuffle=True,seed=args.seed,**common)
    val_ds=tf.keras.utils.image_dataset_from_directory(data_dir/"validation",shuffle=False,**common)
    test_ds=tf.keras.utils.image_dataset_from_directory(data_dir/"test",shuffle=False,**common)
    autotune=tf.data.AUTOTUNE
    train_ds=train_ds.prefetch(autotune); val_ds=val_ds.prefetch(autotune); test_ds=test_ds.prefetch(autotune)

    model,base=build_model(tf,len(classes),args.weights,image_size)
    model_path.parent.mkdir(parents=True,exist_ok=True)
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=args.patience,restore_best_weights=True),
               tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=max(1,args.patience//2),factor=0.2,min_lr=1e-6),
               tf.keras.callbacks.ModelCheckpoint(str(model_path),monitor="val_loss",save_best_only=True)]
    model.fit(train_ds,validation_data=val_ds,epochs=args.epochs,callbacks=callbacks)

    if args.fine_tune_epochs>0:
        base.trainable=True
        for layer in base.layers[:-args.unfreeze_layers]: layer.trainable=False
        for layer in base.layers:
            if isinstance(layer,tf.keras.layers.BatchNormalization): layer.trainable=False
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
                      loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        fine_callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=args.patience,restore_best_weights=True),
                        tf.keras.callbacks.ModelCheckpoint(str(model_path),monitor="val_loss",save_best_only=True)]
        model.fit(train_ds,validation_data=val_ds,epochs=args.fine_tune_epochs,callbacks=fine_callbacks)

    model=tf.keras.models.load_model(model_path,compile=False)
    y_true=[]; y_pred=[]
    for images,labels in test_ds:
        probabilities=model.predict(images,verbose=0)
        y_true.extend(labels.numpy().astype(int).tolist())
        y_pred.extend(probabilities.argmax(axis=1).astype(int).tolist())
    metrics=classification_metrics(y_true,y_pred,classes)
    evaluation_dir=model_path.parent/(model_path.stem+"_evaluation")
    save_evaluation(evaluation_dir,metrics)
    classes_path.write_text(json.dumps({"class_names":classes,"class_to_index":{name:i for i,name in enumerate(classes)}},indent=2),encoding="utf-8")
    metadata={"created_at_utc":datetime.now(timezone.utc).isoformat(),"tensorflow_version":tf.__version__,
              "architecture":"MobileNetV2","weights":"ImageNet" if args.weights.lower()!="none" else None,
              "image_size":image_size,"seed":args.seed,"dataset_dir":str(data_dir),"split_counts":counts,
              "classes":classes,"test_metrics":metrics,"limitations":"Metrics describe only this dataset split; review labels, class balance and leakage before interpretation."}
    metadata_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print((evaluation_dir/"classification_report.txt").read_text(encoding="utf-8"))
    print(f"Model saved: {model_path}\nClass mapping saved: {classes_path}\nEvaluation saved: {evaluation_dir}")
    return metrics


def make_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",default=str(DEFAULT_DATA),help="Root with train/, validation/ and test/ class folders")
    parser.add_argument("--model",default=str(DEFAULT_MODEL))
    parser.add_argument("--weights",choices=("imagenet","none"),default="imagenet")
    parser.add_argument("--epochs",type=int,default=15)
    parser.add_argument("--fine-tune-epochs",type=int,default=5)
    parser.add_argument("--unfreeze-layers",type=int,default=30)
    parser.add_argument("--fine-tune-lr",type=float,default=1e-5)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--image-size",type=int,default=224)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--patience",type=int,default=4)
    parser.add_argument("--overwrite",action="store_true",help="Allow replacing existing model artifacts")
    return parser


def main(argv=None) -> int:
    parser=make_parser(); args=parser.parse_args(argv)
    try:
        train(args)
    except (ValueError,FileExistsError,RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
