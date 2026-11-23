import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from cryptography.fernet import Fernet

from backend import store
from backend.main import (AssistantChatInput, Credentials, EmergencyContactInput, PreferenceUpdate, ReportConfirmationInput, ReportInput,
                          ProfileUpdate, add_emergency_contact, get_me,
                          assistant_chat, clear_assistant_session, confirm_report, create_report, dashboard, get_preferences, get_report, list_emergency_contacts, list_reports, login,
                          current_user, register, require_admin, update_preferences, update_profile)


class OnboardingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = patch.object(store, "DB_PATH", Path(self.temp.name) / "test.db")
        self.db.start()
        self.encryption_key=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()})
        self.encryption_key.start()
        store.initialize()
        self.user_id = register(Credentials(username="onboard_user", password="strong-password"))["user_id"]

    def tearDown(self):
        self.encryption_key.stop()
        self.db.stop()
        self.temp.cleanup()

    def test_registration_and_login_preserve_user_profile(self):
        token = login(Credentials(username="onboard_user", password="strong-password"))
        self.assertTrue(token["access_token"])
        profile = update_profile(ProfileUpdate(display_name="Nami", preferred_language="en"), self.user_id)
        self.assertEqual(profile["display_name"], "Nami")
        self.assertEqual(get_me(self.user_id)["role"], "user")

    def test_login_session_expires_and_is_deleted(self):
        token=login(Credentials(username="onboard_user",password="strong-password"))["access_token"]
        with store.connect() as db:
            db.execute("UPDATE sessions SET expires_at='2000-01-01T00:00:00+00:00' WHERE token=?",(__import__('hashlib').sha256(token.encode()).hexdigest(),))
        self.assertIsNone(current_user(authorization=f"Bearer {token}"))
        with store.connect() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sessions WHERE token=?",(token,)).fetchone())

    def test_location_consent_and_manual_coordinates(self):
        with self.assertRaises(HTTPException) as denied:
            update_preferences(PreferenceUpdate(location_mode="current"), self.user_id)
        self.assertEqual(denied.exception.status_code, 422)
        prefs = update_preferences(PreferenceUpdate(location_mode="manual", manual_latitude=12.97,
                                                      manual_longitude=77.59), self.user_id)
        self.assertEqual(prefs["location_mode"], "manual")
        self.assertEqual(prefs["manual_latitude"], 12.97)
        self.assertEqual(get_preferences(self.user_id)["precise_location_consent"], False)

    def test_emergency_contacts_require_consent_and_are_account_scoped(self):
        with self.assertRaises(HTTPException):
            add_emergency_contact(EmergencyContactInput(name="Contact", phone_e164="+919876543210",
                                                        relationship="friend", consent_confirmed=False), self.user_id)
        saved = add_emergency_contact(EmergencyContactInput(name="Contact", phone_e164="+919876543210",
                                                            relationship="friend", consent_confirmed=True), self.user_id)
        self.assertEqual(len(list_emergency_contacts(self.user_id)), 1)
        self.assertEqual(saved["phone_e164"], "+919876543210")

    def test_admin_role_requires_explicit_operator_configuration(self):
        with self.assertRaises(HTTPException) as denied:
            require_admin(self.user_id)
        self.assertEqual(denied.exception.status_code, 403)
        with patch.dict("os.environ", {"SAFEWALK_ADMIN_USERNAME": "operator"}):
            admin_id = register(Credentials(username="operator", password="strong-password"))["user_id"]
            self.assertEqual(require_admin(admin_id), admin_id)

    def test_private_safety_reports_are_not_listed_to_other_users(self):
        stamp=store.now()
        with store.connect() as db:
            db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("public-env",None,"pothole","road issue",12.97,77.59,2,stamp,stamp,"environmental"))
            db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("private-safety",self.user_id,"harassment","private incident",12.97,77.59,4,stamp,stamp,"crime_report"))
        self.assertEqual({row["id"] for row in list_reports(user_id=None)}, {"public-env"})
        self.assertEqual({row["id"] for row in list_reports(user_id=self.user_id)}, {"public-env","private-safety"})

    def test_dashboard_counts_and_recent_reports_respect_privacy(self):
        stamp=store.now()
        with store.connect() as db:
            for report_id,owner,kind in (("dash-public",None,"environmental"),
                                         ("dash-private",self.user_id,"crime_report")):
                db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (report_id,owner,"sample","detail",12.97,77.59,2,stamp,stamp,kind))
        guest=dashboard(user_id=None)
        account=dashboard(user_id=self.user_id)
        self.assertEqual({row["id"] for row in guest["recent_reports"]},{"dash-public"})
        self.assertEqual({row["id"] for row in account["recent_reports"]},{"dash-public","dash-private"})
        self.assertEqual(account["personal"]["reports"],1)
        self.assertNotIn("description",account["recent_reports"][0])

    def test_private_safety_reports_do_not_enter_shared_kafka_topic(self):
        private=ReportInput(category="harassment",latitude=12.97,longitude=77.59,observation_kind="crime_report")
        with patch("backend.kafka_pipeline.publish_report") as publish:
            response=create_report(private,self.user_id)
        publish.assert_not_called()
        self.assertEqual(response["sync_status"],"server_saved_private")
        environmental=ReportInput(category="broken streetlight",latitude=12.97,longitude=77.59)
        with patch("backend.kafka_pipeline.publish_report",return_value=True) as publish:
            response=create_report(environmental,self.user_id)
        publish.assert_called_once()
        self.assertEqual(response["sync_status"],"kafka_published")

    def test_assistant_persists_only_slots_and_combines_route_request(self):
        first=assistant_chat(AssistantChatInput(message="I am travelling alone, need sanitary napkins, want metro and well-lit roads"),self.user_id)
        self.assertEqual(first["engine"],"local_rules")
        self.assertIn("pharmacy",first["needs"])
        self.assertIn("public_transport",first["needs"])
        self.assertTrue(any("origin" in prompt for prompt in first["follow_up"]))
        with store.connect() as db:
            raw=db.execute("SELECT context_json FROM assistant_sessions WHERE id=?",(first["session_id"],)).fetchone()[0]
        self.assertNotIn("travelling alone",raw)
        route_result={"routes":[{"distance_m":900}],"route":{"distance_m":900}}
        with patch("backend.main.route",return_value=route_result) as route_mock:
            second=assistant_chat(AssistantChatInput(message="Use this destination",session_id=first["session_id"],
                 origin_latitude=12.9716,origin_longitude=77.5946,destination_latitude=12.9750,destination_longitude=77.6000,
                 location_source="manual"),self.user_id)
        route_mock.assert_called_once()
        self.assertTrue(any(item["type"]=="walking_routes" for item in second["recommendations"]))
        self.assertTrue(any("lighting" in item.get("topic","") for item in second["recommendations"]))
        self.assertEqual(clear_assistant_session(first["session_id"],self.user_id)["status"],"cleared")

    def test_anonymous_tracking_and_duplicate_warning(self):
        body=ReportInput(category="harassment",description="text only",latitude=12.9716,longitude=77.5946,
                         observation_kind="crime_report",anonymous=True)
        with patch("backend.kafka_pipeline.publish_report") as publish:
            anonymous=create_report(body,self.user_id)
        publish.assert_not_called()
        self.assertTrue(anonymous["tracking_token"])
        with self.assertRaises(HTTPException) as private:
            get_report(anonymous["id"])
        self.assertEqual(private.exception.status_code,404)
        tracked=get_report(anonymous["id"],tracking_token=anonymous["tracking_token"])
        self.assertEqual(tracked["category"],"harassment")
        self.assertNotIn("user_id",tracked)
        environmental=ReportInput(category="pothole",latitude=12.9716,longitude=77.5946)
        with patch("backend.kafka_pipeline.publish_report",return_value=False):
            first=create_report(environmental,self.user_id)
            second=create_report(environmental,self.user_id)
        self.assertFalse(first["possible_duplicate"])
        self.assertTrue(second["possible_duplicate"])
        self.assertEqual(second["sync_status"],"server_saved")

    def test_independent_report_confirmations(self):
        other_id=register(Credentials(username="second_user",password="strong-password"))["user_id"]
        stamp=store.now()
        with store.connect() as db:
            db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("confirmable",self.user_id,"pothole","surface damage",12.97,77.59,3,stamp,stamp,"environmental"))
        with self.assertRaises(HTTPException) as owner_denied:
            confirm_report("confirmable",ReportConfirmationInput(confirmation="present"),self.user_id)
        self.assertEqual(owner_denied.exception.status_code,403)
        result=confirm_report("confirmable",ReportConfirmationInput(confirmation="present"),other_id)
        self.assertEqual(result["present_confirmations"],1)
        updated=confirm_report("confirmable",ReportConfirmationInput(confirmation="resolved"),other_id)
        self.assertEqual(updated["resolved_confirmations"],1)


if __name__ == "__main__":
    unittest.main()
