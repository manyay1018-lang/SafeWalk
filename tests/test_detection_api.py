import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import HTTPException

from backend import store
from backend.main import (ReportInput, analyze_image_endpoint, analyze_report_road_image,
                          create_report, detect_road_damage_endpoint,
                          experimental_footpath_segmentation_endpoint,
                          infrastructure_model_status_endpoint)


class ReportImageDetectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(store, "DB_PATH", Path(self.tmp.name) / "db.sqlite")
        self.db_patch.start()
        self.key_patch = patch.dict(os.environ, {store.ENCRYPTION_ENV: Fernet.generate_key().decode()})
        self.key_patch.start()
        self.producer_patch = patch("backend.kafka_pipeline.publish_report", return_value=False)
        self.producer_patch.start()
        store.initialize()
        with store.connect() as db:
            self.user = db.execute(
                "INSERT INTO users(username,password_hash,created_at) VALUES('image-user','hash',?)",
                (store.now(),),
            ).lastrowid

    def tearDown(self):
        self.producer_patch.stop()
        self.key_patch.stop()
        self.db_patch.stop()
        self.tmp.cleanup()

    def test_optional_image_predictions_attach_label_to_owned_report_only(self):
        report = create_report(ReportInput(category="pothole", latitude=12.97, longitude=77.59), self.user)

        class Upload:
            content_type = "image/jpeg"
            async def read(self, size):
                return b"not persisted"
            async def close(self):
                pass

        prediction = {"success": True, "detections": [{"class_name": "Pothole", "confidence": .8}]}
        with patch("backend.main.detect_road_damage", return_value=prediction):
            result = asyncio.run(analyze_report_road_image(report["id"], Upload(), self.user))
        self.assertEqual(result["report_image_label"], "Pothole")
        self.assertFalse(result["image_stored"])
        with store.connect() as db:
            saved = db.execute("SELECT image_label FROM reports WHERE id=?", (report["id"],)).fetchone()[0]
        self.assertEqual(saved, "Pothole")

    def test_other_users_cannot_attach_an_image_to_report(self):
        report = create_report(ReportInput(category="pothole", latitude=12.97, longitude=77.59), self.user)
        class Upload:
            content_type = "image/jpeg"
            async def read(self, size): return b"image"
            async def close(self): pass
        with self.assertRaises(HTTPException) as denied:
            asyncio.run(analyze_report_road_image(report["id"], Upload(), self.user + 1))
        self.assertEqual(denied.exception.status_code, 404)

    def test_anonymous_report_owner_can_analyze_photo_with_tracking_token(self):
        report = create_report(ReportInput(category="pothole", latitude=12.97, longitude=77.59, anonymous=True), None)
        class Upload:
            content_type = "image/jpeg"
            async def read(self, size): return b"not persisted"
            async def close(self): pass
        prediction = {"success": True, "detections": [{"class_name": "Pothole", "confidence": .8}]}
        combined = {"road_damage": prediction, "footpath_damage": {"status": "unavailable"},
                    "infrastructure": {"status": "not_trained", "predictions": []},
                    "category_status": {}, "summary": "review aid", "safety_limitation": "not a safety assessment"}
        with patch("backend.main.analyze_uploaded_image", return_value=combined):
            result = asyncio.run(analyze_report_road_image(report["id"], Upload(), None, report["tracking_token"]))
        self.assertEqual(result["report_image_label"], "Pothole")
        self.assertFalse(result["image_stored"])

    def test_anonymous_report_photo_requires_tracking_token(self):
        report = create_report(ReportInput(category="pothole", latitude=12.97, longitude=77.59, anonymous=True), None)
        class Upload:
            content_type = "image/jpeg"
            async def read(self, size): return b"image"
            async def close(self): pass
        with self.assertRaises(HTTPException) as denied:
            asyncio.run(analyze_report_road_image(report["id"], Upload(), None))
        self.assertEqual(denied.exception.status_code, 404)

    def test_missing_inference_runtime_is_reported_as_service_unavailable(self):
        report=create_report(ReportInput(category="pothole",latitude=12.97,longitude=77.59),self.user)
        class Upload:
            content_type="image/jpeg"
            async def read(self,size): return b"image"
            async def close(self): pass
        with patch("backend.main.detect_road_damage",side_effect=RuntimeError("Inference dependencies are unavailable.")):
            with self.assertRaises(HTTPException) as unavailable:
                asyncio.run(analyze_report_road_image(report["id"],Upload(),self.user))
        self.assertEqual(unavailable.exception.status_code,503)

    def test_missing_or_unloadable_checkpoint_returns_safe_503_on_both_image_routes(self):
        import cv2
        import numpy as np
        from backend import road_detection

        encoded_ok, encoded = cv2.imencode(".jpg", np.full((64, 80, 3), 120, dtype=np.uint8))
        self.assertTrue(encoded_ok)
        image_bytes = encoded.tobytes()

        class Upload:
            content_type = "image/jpeg"
            async def read(self, size): return image_bytes
            async def close(self): pass

        endpoints = (detect_road_damage_endpoint, analyze_image_endpoint)
        safe_detail = road_detection.MODEL_UNAVAILABLE_MESSAGE
        missing_path = Path(self.tmp.name) / "missing" / "safewalk_best.pt"
        with patch.object(road_detection, "MODEL_PATH", missing_path), patch.object(road_detection, "_model", None):
            for endpoint in endpoints:
                with self.subTest(endpoint=endpoint.__name__), self.assertRaises(HTTPException) as missing:
                    asyncio.run(endpoint(Upload()))
                self.assertEqual(missing.exception.status_code, 503)
                self.assertEqual(missing.exception.detail, safe_detail)
                self.assertNotIn(self.tmp.name, missing.exception.detail)

        unreadable_path = Path(self.tmp.name) / "unreadable.pt"
        unreadable_path.write_bytes(b"not a model checkpoint")
        with patch.object(road_detection, "MODEL_PATH", unreadable_path), \
             patch.object(road_detection, "_model", None), \
             patch("ultralytics.YOLO", side_effect=ValueError("private checkpoint parsing detail")):
            for endpoint in endpoints:
                with self.subTest(endpoint=endpoint.__name__), self.assertRaises(HTTPException) as unloadable:
                    asyncio.run(endpoint(Upload()))
                self.assertEqual(unloadable.exception.status_code, 503)
                self.assertEqual(unloadable.exception.detail, safe_detail)
                self.assertNotIn("private checkpoint", unloadable.exception.detail)

    def test_combined_image_analysis_keeps_model_results_separate(self):
        class Upload:
            content_type="image/jpeg"
            async def read(self,size): return b"image-bytes"
            async def close(self): pass
        road={"success":True,"detections":[{"class_name":"Pothole","confidence":.83}]}
        infra={"status":"ok","predictions":[{"class_name":"flooding","confidence":.72}]}
        with patch("backend.main.detect_road_damage",return_value=road), patch("backend.main.infer_image_bytes",return_value=infra):
            result=asyncio.run(analyze_image_endpoint(Upload()))
        self.assertEqual(result["road_damage"],road)
        self.assertEqual(result["infrastructure"],infra)
        self.assertIn("cannot assess crime, harassment or overall personal safety",result["safety_limitation"])

    def test_combined_analysis_low_confidence_abstains_and_preserves_legacy_endpoint(self):
        class Upload:
            content_type="image/jpeg"
            async def read(self,size): return b"image-bytes"
            async def close(self): pass
        road={"success":True,"detections":[]}
        low={"status":"low_confidence","predictions":[],"top_candidates":[{"class_name":"flooding","score":.31}]}
        with patch("backend.main.detect_road_damage",return_value=road), patch("backend.main.infer_image_bytes",return_value=low):
            combined=asyncio.run(analyze_image_endpoint(Upload()))
        self.assertEqual(combined["infrastructure"]["status"],"low_confidence")
        self.assertIn("no road damage was detected by the model in the submitted image", combined["summary"])
        self.assertIn("crime, harassment or overall personal safety", combined["safety_limitation"])
        with patch("backend.main.detect_road_damage",return_value=road):
            legacy=asyncio.run(detect_road_damage_endpoint(Upload()))
        self.assertEqual(legacy,road)

    def test_model_status_keeps_streetlight_not_trained_and_footpath_scoped(self):
        result = infrastructure_model_status_endpoint()
        models = result["models"]
        self.assertEqual(models["streetlight_damage"]["status"], "not_trained")
        self.assertIn("UK pole-camera", models["streetlight_damage"]["detail"])
        self.assertIn("cannot establish Bangalore", models["streetlight_damage"]["detail"])
        self.assertIn(models["footpath_damage"]["status"], {"not_trained", "experimental"})

    def test_experimental_footpath_route_marks_output_as_unverified(self):
        class Upload:
            content_type = "image/jpeg"
            async def read(self, size): return b"image-bytes"
            async def close(self): pass

        warning = "Experimental output; not a verified damage finding."
        mocked = {"success": True, "status": "experimental", "warning": warning,
                  "predicted_mask_png_base64": "AA=="}
        with patch("backend.main.infer_footpath_experimental", return_value=mocked):
            result = asyncio.run(experimental_footpath_segmentation_endpoint(Upload()))
        self.assertEqual(result["status"], "experimental")
        self.assertEqual(result["warning"], warning)

    def test_combined_upload_rejects_bad_mime_invalid_and_oversized_images(self):
        class Upload:
            async def read(self,size): return b"x"*size
            async def close(self): pass
        unsupported=Upload(); unsupported.content_type="image/gif"
        with self.assertRaises(HTTPException) as bad_mime:
            asyncio.run(analyze_image_endpoint(unsupported))
        self.assertEqual(bad_mime.exception.status_code,400)
        oversized=Upload(); oversized.content_type="image/jpeg"
        with self.assertRaises(HTTPException) as too_large:
            asyncio.run(analyze_image_endpoint(oversized))
        self.assertEqual(too_large.exception.status_code,413)
        class Invalid:
            content_type="image/jpeg"
            async def read(self,size): return b"bad-image"
            async def close(self): pass
        with patch("backend.main.detect_road_damage",side_effect=ValueError("Invalid image.")):
            with self.assertRaises(HTTPException) as invalid:
                asyncio.run(analyze_image_endpoint(Invalid()))
        self.assertEqual(invalid.exception.status_code,400)


if __name__ == "__main__":
    unittest.main()
