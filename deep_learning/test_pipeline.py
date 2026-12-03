#pipeline testing=checking whether all the stages of machine learning 
#Input: Accepts the road image.
#Preprocessing: Resizes and prepares the image.
#Model loading: Loads the trained YOLO model.
#Inference: Detects road damage.
#Output: Displays the predicted damage class and detection result.
"""TensorFlow-free checks for data preflight and evaluation metric utilities."""
import tempfile
import unittest
from pathlib import Path

import csv

from deep_learning.train import CLASS_NAMES, _binary, multilabel_metrics, save_evaluation, validate_dataset


def write_source_register(root):
    (root/"sources.csv").write_text(
        "source_id,source_url,license_id,attribution\nlocal-test,https://example.invalid/test,CC0-1.0,Test-only fixture\n",
        encoding="utf-8")


class DeepLearningPipelineTests(unittest.TestCase):
    def test_multilabel_metrics_confusion_matrix_and_report(self):
        classes=["normal_infrastructure","flooding"]
        result=multilabel_metrics([[0,1],[1,0],[0,1],[1,0]],
                                  [[.1,.9],[.8,.2],[.7,.3],[.6,.4]],classes)
        self.assertEqual(result["confusion_matrices"]["flooding"],{"tn":2,"fp":0,"fn":1,"tp":1})
        self.assertEqual(result["exact_match_accuracy"],0.75)
        self.assertEqual(result["per_class"]["flooding"]["support"],2)
        conflict=multilabel_metrics([[0,1]],[[.95,.92]],classes)
        self.assertEqual(conflict["confusion_matrices"]["normal_infrastructure"]["fp"],0)
        self.assertEqual(conflict["confusion_matrices"]["flooding"]["tp"],1)

    def test_unknown_labels_are_masked_in_metrics(self):
        result=multilabel_metrics([[-1,1,-1]],[[.9,.9,.8]],["normal_infrastructure","flooding","damaged_road"])
        self.assertEqual(result["per_class"]["normal_infrastructure"]["observed"],0)
        self.assertIsNone(result["per_class"]["normal_infrastructure"]["f1-score"])
        self.assertEqual(result["per_class"]["flooding"]["support"],1)
        self.assertIsNone(result["exact_match_accuracy"])
        self.assertEqual(result["exact_match_samples"],0)
        self.assertEqual(_binary("",Path("manifest.csv"),2,"flooding"),-1)
        self.assertEqual(_binary("?",Path("manifest.csv"),2,"flooding"),-1)

    def test_evaluation_artifacts_are_written(self):
        metrics=multilabel_metrics([[0,1],[1,0]],[[.1,.9],[.9,.1]],["normal_infrastructure","flooding"])
        with tempfile.TemporaryDirectory() as temp:
            history={"loss":[1.,.5],"val_loss":[1.2,.6],"masked_binary_accuracy":[.6,.8],"val_masked_binary_accuracy":[.5,.7]}
            save_evaluation(Path(temp),metrics,history)
            self.assertTrue((Path(temp)/"confusion_matrices.csv").is_file())
            self.assertTrue((Path(temp)/"classification_report.json").is_file())
            self.assertTrue((Path(temp)/"classification_report.txt").is_file())
            self.assertTrue((Path(temp)/"training_history.csv").is_file())
            self.assertTrue((Path(temp)/"training_curves.png").is_file())
            self.assertTrue((Path(temp)/"confusion_matrices.png").is_file())

    def test_dataset_preflight_names_missing_splits_without_creating_data(self):
        with tempfile.TemporaryDirectory() as temp:
            write_source_register(Path(temp))
            with self.assertRaisesRegex(ValueError,"Missing labeled manifest"):
                validate_dataset(Path(temp))

    def test_manifest_validation_requires_real_files_and_group_safe_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_source_register(root)
            for split in ("train","validation","test"):
                (root/f"{split}.csv").write_text("",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"missing required columns"):
                validate_dataset(root)

    def test_manifest_validation_supports_multi_condition_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); write_source_register(root)
            fields=["image_path","group_id","source_id","label_policy_version","review_status",*CLASS_NAMES]
            for split in ("train","validation","test"):
                image=root/f"{split}.jpg"; image.write_bytes(f"unique {split}".encode())
                row={"image_path":image.name,"group_id":split,"source_id":"local-test","label_policy_version":"test-v1","review_status":"approved",**{name:"0" for name in CLASS_NAMES}}
                row["flooding"]="1"; row["damaged_footpath"]="1"
                with (root/f"{split}.csv").open("w",newline="",encoding="utf-8") as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerow(row)
            classes,counts,rows,sources=validate_dataset(root,min_per_class=0)
            self.assertEqual(counts["train"]["images"],1)
            labels=rows["train"][0]["labels"]
            self.assertEqual(labels[classes.index("flooding")],1)
            self.assertEqual(labels[classes.index("damaged_footpath")],1)

    def test_manifest_validation_keeps_unobserved_categories_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); write_source_register(root)
            fields=["image_path","group_id","source_id","label_policy_version","review_status",*CLASS_NAMES]
            for split in ("train","validation","test"):
                image=root/f"{split}.jpg"; image.write_bytes(f"unique {split}".encode())
                row={"image_path":image.name,"group_id":split,"source_id":"local-test","label_policy_version":"test-v1","review_status":"approved",**{name:"?" for name in CLASS_NAMES}}
                row["flooding"]="1"
                with (root/f"{split}.csv").open("w",newline="",encoding="utf-8") as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerow(row)
            classes,counts,rows,sources=validate_dataset(root,min_per_class=0)
            labels=rows["train"][0]["labels"]
            self.assertEqual(labels[classes.index("flooding")],1)
            self.assertEqual(labels[classes.index("damaged_footpath")],-1)
            self.assertEqual(counts["train"]["class_labels"]["damaged_footpath"]["unknown"],1)

    def test_manifest_rejects_same_capture_group_across_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); write_source_register(root)
            fields=["image_path","group_id","source_id","label_policy_version","review_status",*CLASS_NAMES]
            for split in ("train","validation","test"):
                image=root/f"{split}.jpg"; image.write_bytes(f"unique bytes {split}".encode())
                row={"image_path":image.name,"group_id":"same-video","source_id":"local-test","label_policy_version":"test-v1","review_status":"approved",**{name:"1" if name=="normal_infrastructure" else "0" for name in CLASS_NAMES}}
                with (root/f"{split}.csv").open("w",newline="",encoding="utf-8") as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerow(row)
            with self.assertRaisesRegex(ValueError,"occurs in both"):
                validate_dataset(root,min_per_class=0)


if __name__=="__main__": unittest.main()
