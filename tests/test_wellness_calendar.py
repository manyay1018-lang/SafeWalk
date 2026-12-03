import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from backend import store
from backend.main import WellnessJournalInput, create_wellness_journal_entry, list_wellness_journal


class WellnessCalendarTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.dbpatch=patch.object(store,'DB_PATH',Path(self.tmp.name)/'db.sqlite');self.dbpatch.start()
        self.keypatch=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()});self.keypatch.start();store.initialize()
        with store.connect() as db:self.user=db.execute("INSERT INTO users(username,password_hash,created_at) VALUES('calendar-user','x',?)",(store.now(),)).lastrowid
    def tearDown(self):self.keypatch.stop();self.dbpatch.stop();self.tmp.cleanup()

    def test_selected_dates_and_moods_filter_encrypted_saved_entries(self):
        one=create_wellness_journal_entry(WellnessJournalInput(mood='Happy',entry_date='2024-03-17',text='private Sunday',consent_confirmed=True),self.user)
        two=create_wellness_journal_entry(WellnessJournalInput(mood='Stressed',entry_date='2024-03-18',text='private Monday',consent_confirmed=True),self.user)
        self.assertEqual(one['entry_date'],'2024-03-17')
        self.assertEqual([e['id'] for e in list_wellness_journal(date_from='2024-03-18',date_to='2024-03-18',user_id=self.user)],[two['id']])
        self.assertEqual(list_wellness_journal(mood='Happy',user_id=self.user)[0]['entry_date'],'2024-03-17')
        with store.connect() as db:
            rows=db.execute('SELECT payload_ciphertext FROM wellness_journal_entries WHERE user_id=?',(self.user,)).fetchall()
        self.assertTrue(all('private' not in row['payload_ciphertext'] for row in rows))

    def test_invalid_calendar_date_and_new_moods_are_validated(self):
        with self.assertRaises(ValueError): WellnessJournalInput(mood='Happy',entry_date='17-03-2024',consent_confirmed=True)
        self.assertEqual(WellnessJournalInput(mood='Sad',consent_confirmed=True).mood,'Sad')


if __name__=='__main__':unittest.main()
