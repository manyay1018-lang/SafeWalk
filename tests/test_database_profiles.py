import hashlib
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import HTTPException, Response

from backend import store
from backend.main import (
    Credentials, EmergencyContactInput, LoginInput, PreferenceUpdate, PrivateRecordInput, WellnessJournalInput,
    ProfileUpdate, RegistrationInput, ReportInput, SOSInput, add_emergency_contact,
    clear_private_records, delete_all_wellness_journal_entries, create_wellness_journal_entry,
    delete_wellness_journal_entry, update_wellness_journal_entry, list_wellness_journal,
    create_private_record, create_report, admin_reports, get_me, get_preferences,
    get_report, list_emergency_contacts, list_private_records, list_reports, list_sos_events,
    current_user, login, logout, queue_sos, register, require_user, update_preferences, update_profile,
)


class PersistentProfilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(store, "DB_PATH", Path(self.tmp.name) / "safewalk.sqlite")
        self.db_patch.start()
        self.key = Fernet.generate_key().decode()
        self.key_patch = patch.dict(os.environ, {store.ENCRYPTION_ENV: self.key})
        self.key_patch.start()
        store.initialize()
        stamp=store.now()
        with store.connect() as db:
            self.alice=db.execute("INSERT INTO users(username,password_hash,created_at,email_ciphertext,email_lookup,phone_ciphertext,phone_lookup,full_name_ciphertext) VALUES(?,?,?,?,?,?,?,?)",
                ("alice_example","fixture-password-hash",stamp,store.encrypt_sensitive("alice@example.test"),store.sensitive_lookup("email","alice@example.test"),store.encrypt_sensitive("+14155550123"),store.sensitive_lookup("user-phone","+14155550123"),store.encrypt_sensitive("Alice Example"))).lastrowid
            self.bob=db.execute("INSERT INTO users(username,password_hash,created_at,email_ciphertext,email_lookup,phone_ciphertext,phone_lookup,full_name_ciphertext) VALUES(?,?,?,?,?,?,?,?)",
                ("bob_example","fixture-password-hash",stamp,store.encrypt_sensitive("bob@example.test"),store.sensitive_lookup("email","bob@example.test"),store.encrypt_sensitive("+14155550124"),store.sensitive_lookup("user-phone","+14155550124"),store.encrypt_sensitive("Bob Example"))).lastrowid
            for user_id,name in ((self.alice,"Alice Example"),(self.bob,"Bob Example")):
                db.execute("INSERT INTO user_profiles(user_id,display_name,updated_at) VALUES(?,?,?)",(user_id,"",stamp))
                db.execute("INSERT INTO user_preferences(user_id,updated_at) VALUES(?,?)",(user_id,stamp))
                db.execute("INSERT INTO user_roles(user_id,role) VALUES(?, 'user')",(user_id,))

    def tearDown(self):
        self.key_patch.stop()
        self.db_patch.stop()
        self.tmp.cleanup()

    def test_registration_validation_unique_username_email_and_email_login(self):
        created=register(RegistrationInput(full_name="Carol Example",username="carol_example",email="carol@example.test",
            phone_e164="+14155550125",password="StrongPass!789",confirm_password="StrongPass!789"))
        self.assertTrue(login(LoginInput(email="CAROL@example.test",password="StrongPass!789"))["access_token"])
        with self.assertRaises(HTTPException) as duplicate_email:
            register(RegistrationInput(full_name="Other", username="other_example", email="ALICE@example.test",
                phone_e164="+14155550125", password="StrongPass!789", confirm_password="StrongPass!789"))
        self.assertEqual(duplicate_email.exception.status_code, 409)
        with self.assertRaises(HTTPException) as duplicate_username:
            register(RegistrationInput(full_name="Other", username="ALICE_EXAMPLE", email="other@example.test",
                phone_e164="+14155550125", password="StrongPass!789", confirm_password="StrongPass!789"))
        self.assertEqual(duplicate_username.exception.status_code, 409)
        with self.assertRaises(ValueError):
            RegistrationInput(full_name=" ", username="invalid", email="bad-address", phone_e164="123",
                password="StrongPass!789", confirm_password="not-the-same")
        self.assertGreater(created["user_id"],0)

    def test_profile_and_preferences_persist_with_sensitive_identity_encrypted(self):
        profile = update_profile(ProfileUpdate(full_name="Alice Updated", preferred_language="kn"), self.alice)
        self.assertEqual(profile["full_name"], "Alice Updated")
        self.assertEqual(profile["email"], "alice@example.test")
        self.assertEqual(profile["phone_e164"], "+14155550123")
        prefs = update_preferences(PreferenceUpdate(preferred_travel_modes=["walking", "metro"],
            accessibility_preferences={"step_free": True, "avoid_stairs": True},
            route_preferences={"walking_preference": "shortest"}), self.alice)
        self.assertEqual(prefs["preferred_travel_modes"], ["walking", "metro"])
        self.assertTrue(prefs["accessibility_preferences"]["step_free"])
        with store.connect() as db:
            row = db.execute("SELECT full_name_ciphertext,email_ciphertext,phone_ciphertext,password_hash FROM users WHERE id=?", (self.alice,)).fetchone()
        self.assertNotIn("Alice Updated", row["full_name_ciphertext"])
        self.assertNotIn("alice@example.test", row["email_ciphertext"])
        self.assertNotIn("+14155550123", row["phone_ciphertext"])
        self.assertNotIn("StrongPass!123", row["password_hash"])

    def test_emergency_contact_is_encrypted_and_owner_scoped(self):
        saved = add_emergency_contact(EmergencyContactInput(name="Trusted Person", phone_e164="+919876543210",
            relationship="sister", consent_confirmed=True), self.alice)
        self.assertEqual(saved["phone_e164"], "+919876543210")
        self.assertEqual(list_emergency_contacts(self.alice)[0]["name"], "Trusted Person")
        self.assertEqual(list_emergency_contacts(self.bob), [])
        with store.connect() as db:
            row=db.execute("SELECT name,phone_e164,name_ciphertext,phone_ciphertext FROM emergency_contacts WHERE user_id=?",(self.alice,)).fetchone()
        self.assertNotEqual(row["name"], "Trusted Person")
        self.assertNotIn("+919876543210", row["phone_e164"])
        self.assertNotIn("Trusted Person", row["name_ciphertext"])

    def test_encrypted_period_and_journal_records_are_persistent_and_isolated(self):
        period=create_private_record(PrivateRecordInput(record_type="period",data={"last_period_start":"2026-11-01","cycle_days":28}),self.alice)
        create_private_record(PrivateRecordInput(record_type="symptom",data={"note":"private headache note"}),self.alice)
        create_private_record(PrivateRecordInput(record_type="mood",data={"mood":"Anxious"}),self.bob)
        with store.connect() as db:
            cipher=db.execute("SELECT payload_ciphertext FROM private_records WHERE id=?",(period["id"],)).fetchone()[0]
        self.assertNotIn("2026-11-01",cipher)
        store.initialize()  # Simulate application restart against the same file.
        rows=list_private_records(user_id=self.alice)
        self.assertEqual({row["record_type"] for row in rows},{"period","symptom"})
        self.assertEqual(next(row["data"] for row in rows if row["record_type"]=="period")["cycle_days"],28)
        self.assertEqual([row["record_type"] for row in list_private_records(user_id=self.bob)], ["mood"])
        with self.assertRaises(HTTPException) as unauthorized:
            require_user(None)
        self.assertEqual(unauthorized.exception.status_code,401)
        clear_private_records("period",self.alice)
        self.assertNotIn("period",{row["record_type"] for row in list_private_records(user_id=self.alice)})

    def test_private_wellness_journal_crud_consent_ownership_filters_and_encryption(self):
        mood_only=create_wellness_journal_entry(WellnessJournalInput(mood="Calm",consent_confirmed=True),self.alice)
        full=create_wellness_journal_entry(WellnessJournalInput(mood="Anxious",text="Personal note never stored as plaintext",tags=["stress","gratitude"],consent_confirmed=True),self.alice)
        create_wellness_journal_entry(WellnessJournalInput(mood="Lonely",text="Bob's private entry",consent_confirmed=True),self.bob)
        with store.connect() as db:
            row=db.execute("SELECT payload_ciphertext,consent_at FROM wellness_journal_entries WHERE id=?",(full["id"],)).fetchone()
        self.assertNotIn("Personal note never stored as plaintext",row["payload_ciphertext"])
        self.assertNotIn("Anxious",row["payload_ciphertext"])
        self.assertNotIn("gratitude",row["payload_ciphertext"])
        self.assertTrue(row["consent_at"])
        alice_entries=list_wellness_journal(user_id=self.alice)
        self.assertEqual(len(alice_entries),2)
        self.assertEqual(next(x for x in alice_entries if x["id"]==mood_only["id"])["text"],"")
        self.assertEqual(list_wellness_journal(user_id=self.alice,mood="Anxious")[0]["tags"],["stress","gratitude"])
        self.assertEqual(len(list_wellness_journal(user_id=self.bob)),1)
        with self.assertRaises(HTTPException) as foreign_edit:
            update_wellness_journal_entry(full["id"],WellnessJournalInput(mood="Okay",consent_confirmed=True),self.bob)
        self.assertEqual(foreign_edit.exception.status_code,404)
        with self.assertRaises(HTTPException) as foreign_delete:
            delete_wellness_journal_entry(full["id"],self.bob)
        self.assertEqual(foreign_delete.exception.status_code,404)
        edited=update_wellness_journal_entry(full["id"],WellnessJournalInput(mood="Okay",text="Edited note",tags=["happiness"],consent_confirmed=True),self.alice)
        self.assertEqual((edited["mood"],edited["text"],edited["tags"]),("Okay","Edited note",["happiness"]))
        delete_wellness_journal_entry(mood_only["id"],self.alice)
        self.assertEqual([x["id"] for x in list_wellness_journal(user_id=self.alice)],[full["id"]])
        self.assertEqual(delete_all_wellness_journal_entries(self.alice)["count"],1)
        self.assertEqual(list_wellness_journal(user_id=self.alice),[])
        self.assertEqual(len(list_wellness_journal(user_id=self.bob)),1)

    def test_private_wellness_journal_requires_explicit_consent_and_preserves_data_on_key_errors(self):
        with self.assertRaises(ValueError):
            WellnessJournalInput(mood="Calm",consent_confirmed=False)
        with self.assertRaises(ValueError):
            WellnessJournalInput(mood="Calm")
        saved=create_wellness_journal_entry(WellnessJournalInput(mood="Overwhelmed",text="Keep this entry",consent_confirmed=True),self.alice)
        with patch.dict(os.environ,{store.ENCRYPTION_ENV:"invalid-key"}):
            with self.assertRaises(HTTPException) as create_error:
                create_wellness_journal_entry(WellnessJournalInput(mood="Calm",consent_confirmed=True),self.alice)
            self.assertEqual(create_error.exception.status_code,503)
            with self.assertRaises(HTTPException) as read_error:
                list_wellness_journal(user_id=self.alice)
            self.assertEqual(read_error.exception.status_code,503)
            with self.assertRaises(HTTPException) as edit_error:
                update_wellness_journal_entry(saved["id"],WellnessJournalInput(mood="Okay",consent_confirmed=True),self.alice)
            self.assertEqual(edit_error.exception.status_code,503)
        self.assertEqual(list_wellness_journal(user_id=self.alice)[0]["text"],"Keep this entry")

    def test_admin_report_view_does_not_include_private_journal_entries(self):
        private_text="admin must never see this journal text"
        create_wellness_journal_entry(WellnessJournalInput(mood="Anxious",text=private_text,consent_confirmed=True),self.alice)
        with store.connect() as db:
            db.execute("UPDATE user_roles SET role='admin' WHERE user_id=?",(self.bob,))
        visible=admin_reports(user_id=self.bob)
        self.assertNotIn(private_text,str(visible))

    def test_journal_survives_logout_and_login_and_legacy_moods_migrate_without_decryption(self):
        body=Credentials(username="journal_login_user",password="long-safe-password")
        user_id=register(body)["user_id"]
        entry=create_wellness_journal_entry(WellnessJournalInput(mood="Calm",text="Saved across sessions",consent_confirmed=True),user_id)
        first_token=login(body)["access_token"]
        self.assertEqual(current_user(authorization=f"Bearer {first_token}"),user_id)
        logout(Response(),user_id=user_id,authorization=f"Bearer {first_token}",safewalk_session=first_token)
        self.assertIsNone(current_user(authorization=f"Bearer {first_token}"))
        second_token=login(body)["access_token"]
        self.assertEqual(current_user(authorization=f"Bearer {second_token}"),user_id)
        self.assertEqual(list_wellness_journal(user_id=user_id)[0]["text"],"Saved across sessions")
        legacy=create_private_record(PrivateRecordInput(record_type="mood",data={"mood":"Lonely"}),self.bob)
        with patch.dict(os.environ,{store.ENCRYPTION_ENV:"temporarily-invalid"}):
            store.initialize()
        with store.connect() as db:
            migrated=db.execute("SELECT payload_ciphertext,consent_at FROM wellness_journal_entries WHERE id=?",(legacy["id"],)).fetchone()
            source=db.execute("SELECT 1 FROM private_records WHERE id=?",(legacy["id"],)).fetchone()
        self.assertIsNone(source)
        self.assertIsNone(migrated["consent_at"])
        self.assertEqual(list_wellness_journal(user_id=self.bob)[0]["mood"],"Lonely")

    def test_reports_hide_public_text_and_private_safety_location_is_encrypted(self):
        environmental=create_report(ReportInput(category="pothole",description="Alice phone +14155550123",latitude=12.97,longitude=77.59),self.alice)
        private=create_report(ReportInput(category="harassment",description="private incident detail",latitude=12.96,longitude=77.58,observation_kind="crime_report"),self.alice)
        public_row=next(row for row in list_reports(user_id=None) if row["id"]==environmental["id"])
        self.assertNotIn("description",public_row)
        self.assertEqual(get_report(private["id"],user_id=self.alice)["description"],"private incident detail")
        with self.assertRaises(HTTPException) as hidden:
            get_report(private["id"],user_id=self.bob)
        self.assertEqual(hidden.exception.status_code,404)
        with store.connect() as db:
            row=db.execute("SELECT description,description_ciphertext,latitude,longitude,private_location_ciphertext FROM reports WHERE id=?",(private["id"],)).fetchone()
        self.assertEqual(row["description"],"")
        self.assertEqual((row["latitude"],row["longitude"]),(0,0))
        self.assertNotIn("private incident detail",row["description_ciphertext"])
        self.assertNotIn("12.96",row["private_location_ciphertext"])

    def test_report_tracking_requires_login_or_explicit_anonymous_choice(self):
        with self.assertRaises(HTTPException) as denied:
            create_report(ReportInput(category="pothole",latitude=12.97,longitude=77.59),None)
        self.assertEqual(denied.exception.status_code,401)
        anonymous=create_report(ReportInput(category="pothole",latitude=12.97,longitude=77.59,anonymous=True),None)
        self.assertTrue(anonymous["tracking_token"])
        tracked=get_report(anonymous["id"],tracking_token=anonymous["tracking_token"])
        self.assertEqual(tracked["id"],anonymous["id"])

    def test_sos_location_is_encrypted_and_sos_history_is_owner_scoped(self):
        result=queue_sos(SOSInput(latitude=12.97,longitude=77.59,share_location_consent=True),self.alice)
        self.assertEqual(list_sos_events(user_id=self.alice)[0]["latitude"],12.97)
        self.assertEqual(list_sos_events(user_id=self.bob),[])
        with store.connect() as db:
            row=db.execute("SELECT latitude,longitude,location_ciphertext FROM sos_queue WHERE id=?",(result["id"],)).fetchone()
        self.assertIsNone(row["latitude"])
        self.assertNotIn("12.97",row["location_ciphertext"])

    def test_sos_location_requires_explicit_server_side_consent(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as denied:
            queue_sos(SOSInput(latitude=12.97,longitude=77.59),self.alice)
        self.assertEqual(denied.exception.status_code,422)

    def test_legacy_accounts_reports_and_sessions_survive_additive_migration(self):
        with store.connect() as db:
            db.execute("UPDATE users SET full_name_ciphertext=NULL WHERE id=?",(self.alice,))
            db.execute("UPDATE user_profiles SET display_name='Legacy Name' WHERE user_id=?",(self.alice,))
            db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES('legacy-report',?,'pothole','legacy text',12.9,77.6,2,?,?, 'environmental')",(self.alice,store.now(),store.now()))
            db.execute("INSERT INTO sessions(token,user_id,created_at,expires_at) VALUES('legacy-token',?,?,?)",(self.alice,store.now(),store.now()))
        store.initialize()
        self.assertEqual(get_me(self.alice)["full_name"],"Legacy Name")
        with store.connect() as db:
            self.assertIsNotNone(db.execute("SELECT 1 FROM users WHERE id=?",(self.alice,)).fetchone())
            self.assertIsNotNone(db.execute("SELECT 1 FROM reports WHERE id='legacy-report'").fetchone())
            token=db.execute("SELECT token FROM sessions WHERE user_id=?",(self.alice,)).fetchone()[0]
            migration=db.execute("SELECT version FROM schema_migrations").fetchone()[0]
        self.assertEqual(token,hashlib.sha256(b"legacy-token").hexdigest())
        self.assertEqual(migration,1)


if __name__ == "__main__":
    unittest.main()
