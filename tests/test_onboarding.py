import tempfile
import unittest
import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from cryptography.fernet import Fernet

from backend import assistant as assistant_rules, store
from backend import main as main_module
from backend.main import (AssistantChatInput, Credentials, LoginInput, EmergencyContactInput, PreferenceUpdate, ReportConfirmationInput, ReportInput, ReportVerificationUpdate,
                          ProfileUpdate, add_emergency_contact, get_me,
                          assistant_chat, clear_assistant_session, confirm_report, create_report, dashboard, get_preferences, get_report, list_emergency_contacts, list_reports, login,
                          admin_reports, bootstrap_owner_account, current_user, logout, register, require_admin, update_report_verification, update_preferences, update_profile)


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

    def test_logout_revokes_session_and_clears_cookie(self):
        token=login(Credentials(username="onboard_user",password="strong-password"))["access_token"]
        response=__import__("fastapi").Response()
        logout(response,user_id=self.user_id,authorization=f"Bearer {token}",safewalk_session=None)
        self.assertIsNone(current_user(authorization=f"Bearer {token}"))
        self.assertIn("safewalk_session",response.headers.get("set-cookie",""))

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

    def test_public_registration_cannot_claim_admin_username(self):
        with self.assertRaises(HTTPException) as denied:
            require_admin(self.user_id)
        self.assertEqual(denied.exception.status_code, 403)
        with patch.dict("os.environ", {"SAFEWALK_ADMIN_USERNAME": "operator"}):
            public_id = register(Credentials(username="operator", password="strong-password"))["user_id"]
            with self.assertRaises(HTTPException) as public_denied:
                require_admin(public_id)
            self.assertEqual(public_denied.exception.status_code,403)

    def test_owner_is_bootstrapped_only_from_email_and_environment_password(self):
        with patch.dict("os.environ", {"SAFEWALK_ADMIN_EMAIL":"owner@example.test",
                                      "SAFEWALK_ADMIN_PASSWORD":"owner-password-strong"}, clear=False):
            bootstrap_owner_account()
            owner=login(LoginInput(email="OWNER@example.test",password="owner-password-strong"))
            owner_id=current_user(authorization=f"Bearer {owner['access_token']}")
            self.assertEqual(require_admin(owner_id),owner_id)
            with store.connect() as db:
                db.execute("UPDATE user_roles SET role='admin' WHERE user_id=?",(self.user_id,))
            bootstrap_owner_account()
            with self.assertRaises(HTTPException) as revoked:
                require_admin(self.user_id)
            self.assertEqual(revoked.exception.status_code,403)

    def test_admin_report_review_note_is_private_and_timestamped(self):
        report=create_report(ReportInput(category="pothole",latitude=12.97,longitude=77.59),self.user_id)
        with patch.dict("os.environ", {"SAFEWALK_ADMIN_EMAIL":"reviewer@example.test",
                                      "SAFEWALK_ADMIN_PASSWORD":"reviewer-password-strong"}, clear=False):
            bootstrap_owner_account()
            token=login(LoginInput(email="reviewer@example.test",password="reviewer-password-strong"))
            admin_id=current_user(authorization=f"Bearer {token['access_token']}")
            result=update_report_verification(report["id"],ReportVerificationUpdate(
                verification_status="verified",note="Checked in the demo review."),admin_id)
            self.assertTrue(result["reviewed_at"])
            entry=next(row for row in admin_reports(user_id=admin_id) if row["id"]==report["id"])
            self.assertEqual(entry["review"]["note"],"Checked in the demo review.")
            self.assertEqual(entry["review"]["action"],"verification:verified")
            user_report=get_report(report["id"],user_id=self.user_id)
            self.assertNotIn("review",user_report)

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
        self.assertFalse(assistant_rules.classify_message("I am travelling alone, need sanitary napkins, want metro and well-lit roads")["route_requested"],
                         "Travelling alone should not be mistaken for asking for directions.")
        self.assertTrue(any("starting place" in prompt for prompt in first["follow_up"]))
        with store.connect() as db:
            raw=db.execute("SELECT context_json FROM assistant_sessions WHERE id=?",(first["session_id"],)).fetchone()[0]
        self.assertNotIn("travelling alone",raw)
        combined=assistant_rules.classify_message("Travel to a pharmacy by metro and walking, and find a place to wait nearby")
        self.assertTrue(combined["route_requested"])
        self.assertTrue(combined["transit_requested"])
        self.assertIn("pharmacy",combined["needs"])
        self.assertIn("waiting_place",combined["needs"])
        route_result={"routes":[{"distance_m":900}],"route":{"distance_m":900}}
        with patch("backend.main.route",return_value=route_result) as route_mock:
            second=assistant_chat(AssistantChatInput(message="Use this destination",session_id=first["session_id"],
                 origin_latitude=12.9716,origin_longitude=77.5946,destination_latitude=12.9750,destination_longitude=77.6000,
                 location_source="manual"),self.user_id)
        route_mock.assert_called_once()
        self.assertTrue(any(item["type"]=="walking_routes" for item in second["recommendations"]))
        self.assertTrue(any("lighting" in item.get("topic","") for item in second["recommendations"]))
        self.assertEqual(clear_assistant_session(first["session_id"],self.user_id)["status"],"cleared")

    def test_assistant_facility_request_ignores_a_stale_selected_destination(self):
        request=AssistantChatInput(message="I need sanitary napkins",origin_latitude=37.422,
            origin_longitude=-122.084,destination_latitude=37.423,destination_longitude=-122.083,
            location_source="manual")
        with patch.object(main_module,"_assistant_facilities",return_value=[]), patch.object(main_module,"route") as route_mock:
            result=assistant_chat(request,self.user_id)
        route_mock.assert_not_called()
        self.assertIn("pharmacy",result["needs"])
        self.assertNotIn("could not calculate that route",result["response"])

    def test_assistant_facility_followups_replace_categories_and_reuse_real_results(self):
        with tempfile.TemporaryDirectory() as folder:
            road_db=Path(folder)/"roads.sqlite"
            db=sqlite3.connect(road_db)
            try:
                db.execute("CREATE TABLE facilities(id TEXT,category TEXT,name TEXT,lat REAL,lon REAL,osm_type TEXT,address TEXT,transport_type TEXT)")
                db.executemany("INSERT INTO facilities VALUES(?,?,?,?,?,?,?,?)",[
                    ("p1","pharmacy","Mapped Pharmacy",12.9717,77.5947,"node","1 Real Road",""),
                    ("h1","hospital","Mapped Hospital",12.9718,77.5948,"node","2 Health Lane",""),
                ])
                db.commit()
            finally:
                db.close()
            with patch.object(main_module,"ROAD_DB_PATH",road_db):
                first=assistant_chat(AssistantChatInput(message="I need sanitary napkins and washrooms.",
                    origin_latitude=12.9716,origin_longitude=77.5946,location_source="manual"),self.user_id)
                self.assertEqual(set(first["needs"]),{"pharmacy","toilet"})
                self.assertEqual([r["category"] for r in first["recommendations"] if r["type"]=="facility"],["pharmacy"])
                self.assertIn("no mapped washrooms",first["response"])
                shown=assistant_chat(AssistantChatInput(message="Show them on the map.",session_id=first["session_id"]),self.user_id)
                self.assertTrue(shown["map_requested"])
                shown_facilities=[r for r in shown["recommendations"] if r["type"]=="facility"]
                self.assertEqual([r["category"] for r in shown_facilities],["pharmacy"])
                self.assertEqual((shown_facilities[0]["latitude"],shown_facilities[0]["longitude"]),(12.9717,77.5947))
                washrooms=assistant_chat(AssistantChatInput(message="Where can I find washrooms?",session_id=first["session_id"]),self.user_id)
                self.assertEqual(washrooms["needs"],["toilet"])
                self.assertFalse(any(r.get("category")=="pharmacy" for r in washrooms["recommendations"]))
                pharmacies=assistant_chat(AssistantChatInput(message="Show me pharmacies only.",session_id=first["session_id"]),self.user_id)
                self.assertEqual(pharmacies["needs"],["pharmacy"])
                hospital=assistant_chat(AssistantChatInput(message="Find a hospital nearby.",session_id=first["session_id"]),self.user_id)
                self.assertEqual({r["category"] for r in hospital["recommendations"] if r["type"]=="facility"},{"hospital"})
                with patch.object(main_module,"route",side_effect=HTTPException(422,"Selected point is outside the cached pedestrian graph coverage.")):
                    route_answer=assistant_chat(AssistantChatInput(message="Can you calculate a walking route to the nearest pharmacy?",session_id=first["session_id"]),self.user_id)
                self.assertTrue(any(r["type"]=="facility" for r in route_answer["recommendations"]))
                self.assertIn("outside the locally mapped Bengaluru",route_answer["response"])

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
