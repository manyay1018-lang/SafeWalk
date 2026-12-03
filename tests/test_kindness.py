import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import HTTPException

from backend import store
from backend.main import (KindnessOfferDecision, KindnessPreferenceInput, KindnessRequestInput, KindnessReportInput,
    CompanionMessageInput, create_kindness_offer, create_kindness_request, decide_kindness_offer,
    get_kindness_messages, list_kindness_offers, list_kindness_requests, report_kindness_offer,
    report_kindness_request_owner, save_kindness_preferences, send_kindness_message, withdraw_kindness_request)


class KindnessCornerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.dbpatch=patch.object(store,'DB_PATH',Path(self.tmp.name)/'db.sqlite'); self.dbpatch.start()
        self.keypatch=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()}); self.keypatch.start(); store.initialize()
        with store.connect() as db:
            stamp=store.now(); self.alice=db.execute("INSERT INTO users(username,password_hash,created_at) VALUES('alice','x',?)",(stamp,)).lastrowid
            self.bob=db.execute("INSERT INTO users(username,password_hash,created_at) VALUES('bob','x',?)",(stamp,)).lastrowid

    def tearDown(self): self.keypatch.stop();self.dbpatch.stop();self.tmp.cleanup()

    def test_opt_in_offer_acceptance_encrypted_messages_and_opt_out(self):
        with self.assertRaises(HTTPException): create_kindness_request(KindnessRequestInput(category='lonely'),self.alice)
        save_kindness_preferences(KindnessPreferenceInput(opted_in=True,alias='Green Finch'),self.alice)
        save_kindness_preferences(KindnessPreferenceInput(opted_in=True,alias='Blue Kite'),self.bob)
        request=create_kindness_request(KindnessRequestInput(category='difficult_day',use_alias=False),self.alice)
        feed=list_kindness_requests(self.bob); self.assertEqual(len(feed),1); self.assertEqual(feed[0]['alias'],'Community member')
        self.assertNotIn('user_id',feed[0]);self.assertNotIn('email',feed[0]);self.assertNotIn('phone',feed[0])
        offer=create_kindness_offer(request['id'],self.bob)
        with self.assertRaises(HTTPException): send_kindness_message(offer['id'],CompanionMessageInput(message='too early'),self.bob)
        decide_kindness_offer(offer['id'],KindnessOfferDecision(status='accepted'),self.alice)
        self.assertEqual(list_kindness_offers(self.alice)['incoming'][0]['status'],'accepted')
        message=send_kindness_message(offer['id'],CompanionMessageInput(message='I can listen.'),self.bob)
        self.assertEqual(get_kindness_messages(offer['id'],self.alice)[0]['message'],'I can listen.')
        with store.connect() as db:
            cipher=db.execute('SELECT message_ciphertext FROM kindness_messages WHERE id=?',(message['id'],)).fetchone()[0]
        self.assertNotIn('listen',cipher)
        with self.assertRaises(HTTPException): create_kindness_offer(request['id'],self.bob)
        withdraw_kindness_request(request['id'],self.alice)
        with self.assertRaises(HTTPException): get_kindness_messages(offer['id'],self.bob)
        declined_request=create_kindness_request(KindnessRequestInput(category='listen'),self.alice)
        declined_offer=create_kindness_offer(declined_request['id'],self.bob)
        decide_kindness_offer(declined_offer['id'],KindnessOfferDecision(status='rejected'),self.alice)
        self.assertEqual(list_kindness_offers(self.bob)['outgoing'][0]['status'],'rejected')
        with self.assertRaises(HTTPException): send_kindness_message(declined_offer['id'],CompanionMessageInput(message='not accepted'),self.bob)

    def test_opt_out_withdraws_discoverable_requests(self):
        save_kindness_preferences(KindnessPreferenceInput(opted_in=True),self.bob)
        save_kindness_preferences(KindnessPreferenceInput(opted_in=True),self.alice)
        post=create_kindness_request(KindnessRequestInput(category='encouragement'),self.bob)
        self.assertEqual(len(list_kindness_requests(self.alice)),1)
        report=report_kindness_request_owner(post['id'],KindnessReportInput(reason='Request seems abusive.'),self.alice)
        self.assertEqual(report['status'],'open')
        with store.connect() as db:
            saved=db.execute('SELECT reason FROM kindness_reports WHERE id=?',(report['id'],)).fetchone()[0]
            db.execute('DELETE FROM companion_blocks WHERE user_id=? AND blocked_user_id=?',(self.alice,self.bob))
        self.assertNotIn('abusive',saved)
        self.assertEqual(len(list_kindness_requests(self.alice)),1)
        save_kindness_preferences(KindnessPreferenceInput(opted_in=False),self.bob)
        self.assertEqual(list_kindness_requests(self.alice),[])
        with self.assertRaises(HTTPException): create_kindness_offer(post['id'],self.alice)

    def test_public_alias_rejects_contact_details_and_precise_location(self):
        from pydantic import ValidationError
        for alias in ('person@example.test','+14155550123','12.971600, 77.594600'):
            with self.assertRaises(ValidationError): KindnessPreferenceInput(opted_in=True,alias=alias)


if __name__=='__main__': unittest.main()
