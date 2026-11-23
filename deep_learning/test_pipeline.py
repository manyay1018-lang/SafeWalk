"""TensorFlow-free checks for data preflight and evaluation metric utilities."""
import tempfile
import unittest
from pathlib import Path

from deep_learning.train import classification_metrics, save_evaluation, validate_dataset


class DeepLearningPipelineTests(unittest.TestCase):
    def test_metrics_confusion_matrix_and_report(self):
        result=classification_metrics([0,0,1,1],[0,1,1,0],["pothole","normal_infrastructure"])
        self.assertEqual(result["confusion_matrix"],[[1,1],[1,1]])
        self.assertEqual(result["accuracy"],0.5)
        self.assertEqual(result["per_class"]["pothole"]["support"],2)

    def test_evaluation_artifacts_are_written(self):
        metrics=classification_metrics([0,1],[0,1],["pothole","normal_infrastructure"])
        with tempfile.TemporaryDirectory() as temp:
            save_evaluation(Path(temp),metrics)
            self.assertTrue((Path(temp)/"confusion_matrix.csv").is_file())
            self.assertTrue((Path(temp)/"classification_report.json").is_file())
            self.assertTrue((Path(temp)/"classification_report.txt").is_file())

    def test_dataset_preflight_names_missing_splits_without_creating_data(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError,"Missing labeled image split"):
                validate_dataset(Path(temp))


if __name__=="__main__": unittest.main()
