import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import HTTPException

from backend import store
from backend.main import (
    Credentials, ReportConfirmationInput, ReportInput, ReportStatusUpdate,
    ReportVerificationUpdate, confirm_report, create_report, my_report_details,
    my_reports, register, track_anonymous_report, update_report_status,
    update_report_verification,
)


class MyReportsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.db_patch=patch.object(store,"DB_PATH",Path(self.temp.name)/"reports.sqlite")
        self.db_patch.start()
        self.key_patch=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()})
        self.key_patch.start();store.initialize()
        self.alice=register(Credentials(username="reports_alice",password="strong-password"))["user_id"]
        self.bob=register(Credentials(username="reports_bob",password="strong-password"))["user_id"]
        with store.connect() as db:
            db.execute("UPDATE user_roles SET role='admin' WHERE user_id=?",(self.bob,))

    def tearDown(self):
        self.key_patch.stop();self.db_patch.stop();self.temp.cleanup()

    def submit(self,category="pothole",description="",anonymous=False,kind="environmental"):
        with patch("backend.kafka_pipeline.publish_report",return_value=False):
            return create_report(ReportInput(category=category,description=description,latitude=12.9716,
                longitude=77.5946,severity=3,observation_kind=kind,anonymous=anonymous),self.alice)

    def test_identified_and_anonymous_reports_are_separate_and_token_tracking_is_strict(self):
        identified=self.submit(description="Account-linked report")
        anonymous=self.submit(category="harassment",description="Anonymous private incident",anonymous=True,kind="crime_report")
        listed=my_reports(user_id=self.alice)
        self.assertEqual([row["id"] for row in listed["reports"]],[identified["id"]])
        self.assertIsNone(anonymous.get("user_id"))
        self.assertNotIn("tracking_token",listed)
        self.assertEqual(my_reports(user_id=self.bob)["reports"],[])
        with self.assertRaises(HTTPException) as wrong_token:
            track_anonymous_report(anonymous["id"],"wrong-token-which-is-long-enough")
        self.assertEqual(wrong_token.exception.status_code,404)
        tracked=track_anonymous_report(anonymous["id"],anonymous["tracking_token"])
        self.assertEqual(tracked["description"],"Anonymous private incident")
        self.assertNotIn("tracking_token",tracked)
        self.assertNotIn("tracking_token_hash",tracked)
        tracked_by_header=track_anonymous_report(anonymous["id"],None,anonymous["tracking_token"])
        self.assertEqual(tracked_by_header["id"],anonymous["id"])

    def test_user_details_are_owner_scoped_and_private_incident_location_is_decrypted_for_owner(self):
        report=self.submit(description="Private incident narrative",kind="crime_report")
        detail=my_report_details(report["id"],user_id=self.alice)
        self.assertEqual(detail["report"]["description"],"Private incident narrative")
        self.assertAlmostEqual(detail["report"]["latitude"],12.9716)
        with self.assertRaises(HTTPException) as foreign:
            my_report_details(report["id"],user_id=self.bob)
        self.assertEqual(foreign.exception.status_code,404)

    def test_summary_review_visibility_and_status_history_use_real_report_rows(self):
        report=self.submit(description="Visible only to reporter")
        with patch("backend.kafka_pipeline.publish_report",return_value=False):
            confirm_report(report["id"],ReportConfirmationInput(confirmation="present"),self.bob)
        update_report_status(report["id"],ReportStatusUpdate(status="under_review",note="Internal handling note"),self.bob)
        update_report_verification(report["id"],ReportVerificationUpdate(verification_status="verified",note="Safe update for reporter",safe_for_reporter=True),self.bob)
        details=my_report_details(report["id"],user_id=self.alice)
        self.assertEqual(details["report"]["status"],"under_review")
        self.assertEqual(details["report"]["verification_status"],"verified")
        self.assertEqual(details["community_confirmations"]["present"],1)
        self.assertEqual([note["note"] for note in details["review_notes"]],["Safe update for reporter"])
        self.assertEqual({item["action"] for item in details["status_history"]},{"submitted","status:under_review","verification:verified"})
        summary=my_reports(user_id=self.alice)["summary"]
        self.assertEqual(summary,{"total":1,"open":0,"pending_review":0,"verified":1,"rejected":0,"resolved":0})
        self.assertEqual(len(my_reports(status="under_review",user_id=self.alice)["reports"]),1)

    def test_additive_migration_preserves_old_review_history_and_defaults_notes_private(self):
        report=self.submit(description="Existing report")
        with store.connect() as db:
            db.execute("INSERT INTO report_review_history(report_id,admin_user_id,action,note_ciphertext,created_at,reporter_visible) VALUES(?,?,?,?,?,1)",
                (report["id"],self.bob,"verification:verified",store.encrypt_sensitive("Existing reviewer note"),store.now()))
            db.execute("ALTER TABLE report_review_history DROP COLUMN reporter_visible")
        store.initialize()
        with store.connect() as db:
            history=db.execute("SELECT action,note_ciphertext,reporter_visible FROM report_review_history WHERE report_id=?",(report["id"],)).fetchone()
        self.assertEqual(history["action"],"verification:verified")
        self.assertEqual(store.decrypt_sensitive(history["note_ciphertext"]),"Existing reviewer note")
        self.assertEqual(history["reporter_visible"],0)


if __name__=="__main__":
    unittest.main()
