import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import HTTPException

from backend import store
from backend.main import (
    CompanionMessageInput, CompanionProfileInput, CompanionRequestDecision, CompanionTripInput, RegistrationInput,
    block_companion_user, companion_matches, create_companion_trip, decide_companion_request,
    disable_companion_matching,
    get_companion_messages, request_companion_connection, save_companion_profile,
    send_companion_message, register, companion_requests,
)


class CompanionPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db_patch=patch.object(store,"DB_PATH",Path(self.tmp.name)/"db.sqlite")
        self.db_patch.start()
        self.key_patch=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()})
        self.key_patch.start(); store.initialize()
        with store.connect() as db:
            self.alice=db.execute("INSERT INTO users(username,password_hash,created_at) VALUES('alice','x',?)",(store.now(),)).lastrowid
            self.bob=db.execute("INSERT INTO users(username,password_hash,created_at) VALUES('bob','x',?)",(store.now(),)).lastrowid

    def tearDown(self):
        self.key_patch.stop(); self.db_patch.stop(); self.tmp.cleanup()

    def test_matching_is_opt_in_and_requires_mutual_request_acceptance(self):
        with self.assertRaises(HTTPException):
            create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="evening"),self.alice)
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Alice",women_only_confirmed=True),self.alice)
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Bee",women_only_confirmed=True),self.bob)
        alice_trip=create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="evening"),self.alice)
        create_companion_trip(CompanionTripInput(destination_area="central bengaluru",departure_window="after work"),self.bob)
        match=companion_matches(self.alice)[0]
        self.assertEqual(match["alias"],"Bee")
        self.assertEqual(match["departure_window"],"Weekday evening")
        self.assertEqual(match["travel_mode"],"walking")
        self.assertIn("overlapping departure window",match["compatibility"])
        self.assertFalse(match["live_location_shared"])
        with store.connect() as db:
            row=db.execute("SELECT destination_ciphertext,destination_key,departure_window,departure_window_ciphertext FROM companion_trips WHERE user_id=? ORDER BY created_at DESC LIMIT 1",(self.bob,)).fetchone()
        self.assertNotIn("Central Bengaluru",row["destination_ciphertext"])
        self.assertNotIn("Central Bengaluru",row["destination_key"])
        self.assertEqual(row["departure_window"],"")
        self.assertNotIn("after work",row["departure_window_ciphertext"])
        connection=request_companion_connection(match["trip_id"],self.alice)
        self.assertEqual(connection["status"],"pending")
        self.assertEqual(companion_matches(self.alice)[0]["connection_status"],"pending")
        with self.assertRaises(HTTPException):
            request_companion_connection(match["trip_id"],self.alice)
        with self.assertRaises(HTTPException):
            send_companion_message(connection["id"],CompanionMessageInput(message="too early"),self.alice)
        accepted=decide_companion_request(connection["id"],CompanionRequestDecision(status="accepted"),self.bob)
        self.assertEqual(accepted["status"],"accepted")
        self.assertEqual(companion_matches(self.alice)[0]["connection_status"],"accepted")
        self.assertEqual(alice_trip["status"],"open")
        message=send_companion_message(connection["id"],CompanionMessageInput(message="Let's meet at the public station entrance."),self.alice)
        self.assertTrue(message["id"])
        self.assertEqual(get_companion_messages(connection["id"],self.bob)[0]["message"],"Let's meet at the public station entrance.")
        with store.connect() as db:
            cipher=db.execute("SELECT message_ciphertext FROM companion_messages WHERE id=?",(message["id"],)).fetchone()[0]
        self.assertNotIn("public station",cipher)
        block_companion_user(self.alice,self.bob)
        with self.assertRaises(HTTPException):
            get_companion_messages(connection["id"],self.bob)

    def test_opt_out_closes_open_travel_interests(self):
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Alice",women_only_confirmed=True),self.alice)
        trip=create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="evening"),self.alice)
        save_companion_profile(CompanionProfileInput(opted_in=False,alias="Alice"),self.alice)
        with store.connect() as db:
            status=db.execute("SELECT status FROM companion_trips WHERE id=?",(trip["id"],)).fetchone()[0]
        self.assertEqual(status,"closed")

    def test_two_registered_accounts_complete_discovery_and_connection_workflow(self):
        alice=register(RegistrationInput(full_name="Alice Example",username="alice_journey",email="alice-journal@example.test",phone_e164="+14155551001",password="StrongPass!123",confirm_password="StrongPass!123"))["user_id"]
        bob=register(RegistrationInput(full_name="Bob Example",username="bob_journey",email="bob-journal@example.test",phone_e164="+14155551002",password="StrongPass!456",confirm_password="StrongPass!456"))["user_id"]
        for user_id,alias in ((alice,"Green Finch"),(bob,"Blue Kite")):
            save_companion_profile(CompanionProfileInput(opted_in=True,alias=alias,women_only_confirmed=True),user_id)
            create_companion_trip(CompanionTripInput(destination_area="Indiranagar",departure_window="weekday_evening"),user_id)
        alice_matches=companion_matches(alice)
        bob_matches=companion_matches(bob)
        self.assertEqual([entry["alias"] for entry in alice_matches],["Blue Kite"])
        self.assertEqual([entry["alias"] for entry in bob_matches],["Green Finch"])
        self.assertNotIn("email",alice_matches[0])
        self.assertNotIn("phone_e164",alice_matches[0])
        self.assertNotIn("exact_departure_time",alice_matches[0])
        request=request_companion_connection(alice_matches[0]["trip_id"],alice)
        self.assertEqual(companion_requests(alice)["outgoing"][0]["status"],"pending")
        self.assertEqual(companion_requests(bob)["incoming"][0]["status"],"pending")
        with self.assertRaises(HTTPException):
            send_companion_message(request["id"],CompanionMessageInput(message="before acceptance"),alice)
        decide_companion_request(request["id"],CompanionRequestDecision(status="accepted"),bob)
        self.assertEqual(companion_requests(alice)["outgoing"][0]["status"],"accepted")
        self.assertEqual(companion_requests(bob)["incoming"][0]["status"],"accepted")
        send_companion_message(request["id"],CompanionMessageInput(message="Hello from the station lobby"),alice)
        self.assertEqual(get_companion_messages(request["id"],bob)[0]["message"],"Hello from the station lobby")
        save_companion_profile(CompanionProfileInput(opted_in=False,alias="Blue Kite"),bob)
        self.assertEqual(companion_matches(alice),[])

    def test_only_overlapping_broad_windows_match_and_exact_times_are_rejected(self):
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Alice",women_only_confirmed=True),self.alice)
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Bee",women_only_confirmed=True),self.bob)
        create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="weekday_evening"),self.alice)
        create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="weekend_morning"),self.bob)
        self.assertEqual(companion_matches(self.alice),[])
        with self.assertRaises(ValueError):
            CompanionTripInput(destination_area="Central Bengaluru",departure_window="6:30 pm")
        with self.assertRaises(ValueError):
            CompanionTripInput(destination_area="12 Main Street, Central Bengaluru",departure_window="weekday_evening")
        with self.assertRaises(ValueError):
            CompanionProfileInput(opted_in=True,alias="No confirmation")
        self.assertFalse(CompanionProfileInput(opted_in=False).opted_in)

    def test_recipient_can_reject_request_and_opted_out_candidate_is_never_discovered(self):
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Alice",women_only_confirmed=True),self.alice)
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Bee",women_only_confirmed=True),self.bob)
        create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="weekday_evening"),self.alice)
        bob_trip=create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="weekday_evening"),self.bob)
        with store.connect() as db:
            db.execute("UPDATE companion_profiles SET opted_in=0 WHERE user_id=?",(self.bob,))
        self.assertEqual(companion_matches(self.alice),[])
        with store.connect() as db:
            db.execute("UPDATE companion_profiles SET opted_in=1 WHERE user_id=?",(self.bob,))
        request=request_companion_connection(bob_trip["id"],self.alice)
        decision=decide_companion_request(request["id"],CompanionRequestDecision(status="rejected"),self.bob)
        self.assertEqual(decision["status"],"rejected")
        self.assertEqual(companion_requests(self.alice)["outgoing"][0]["status"],"rejected")

    def test_admin_moderation_disables_profile_and_closes_trips(self):
        save_companion_profile(CompanionProfileInput(opted_in=True,alias="Bee",women_only_confirmed=True),self.bob)
        trip=create_companion_trip(CompanionTripInput(destination_area="Central Bengaluru",departure_window="evening"),self.bob)
        result=disable_companion_matching(self.bob,self.alice)
        self.assertEqual(result["matching"],"disabled")
        with store.connect() as db:
            self.assertEqual(db.execute("SELECT opted_in FROM companion_profiles WHERE user_id=?",(self.bob,)).fetchone()[0],0)
            self.assertEqual(db.execute("SELECT status FROM companion_trips WHERE id=?",(trip["id"],)).fetchone()[0],"closed")


if __name__=="__main__":
    unittest.main()
