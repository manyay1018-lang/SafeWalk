import unittest
from unittest.mock import patch

import cv2
import numpy as np

from deep_learning.infer import infer_image_bytes
from deep_learning.train import CLASS_NAMES


class FakeClassifier:
    input_shape = (None, 32, 32, 3)

    def __init__(self, scores):
        self.scores = np.asarray([scores], dtype=np.float32)

    def predict(self, images, verbose=0):
        self.last_shape = images.shape
        return self.scores


def encoded_image():
    ok, data = cv2.imencode(".jpg", np.full((64, 80, 3), 120, dtype=np.uint8))
    if not ok:
        raise RuntimeError("OpenCV failed to encode the test fixture")
    return data.tobytes()


class InfrastructureInferenceTests(unittest.TestCase):
    def test_multilabel_predictions_can_report_multiple_conditions(self):
        scores = [.05, .82, .74, .04, .03, .08, .02]
        model = FakeClassifier(scores)
        with patch("deep_learning.infer._load_model", return_value=(model, CLASS_NAMES)):
            result = infer_image_bytes(encoded_image())
        self.assertEqual(result["status"], "ok")
        self.assertEqual({item["class_name"] for item in result["predictions"]}, {"damaged_footpath", "blocked_footpath"})
        self.assertEqual(model.last_shape, (1, 32, 32, 3))

    def test_low_confidence_abstains_and_normal_cannot_conflict_with_defect(self):
        low = FakeClassifier([.4, .2, .3, .1, .1, .1, .2])
        with patch("deep_learning.infer._load_model", return_value=(low, CLASS_NAMES)):
            result = infer_image_bytes(encoded_image(), threshold=.5)
        self.assertEqual(result["status"], "low_confidence")
        self.assertEqual(result["predictions"], [])

        conflict = FakeClassifier([.9, .75, .1, .1, .1, .1, .1])
        with patch("deep_learning.infer._load_model", return_value=(conflict, CLASS_NAMES)):
            result = infer_image_bytes(encoded_image(), threshold=.5)
        self.assertEqual([item["class_name"] for item in result["predictions"]], ["damaged_footpath"])

    def test_empty_or_invalid_image_bytes_are_rejected(self):
        model = FakeClassifier([.1] * len(CLASS_NAMES))
        with patch("deep_learning.infer._load_model", return_value=(model, CLASS_NAMES)):
            with self.assertRaisesRegex(ValueError, "empty"):
                infer_image_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Invalid or unsupported"):
                infer_image_bytes(b"not an image")


if __name__ == "__main__":
    unittest.main()
