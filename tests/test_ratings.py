import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from cryptography.fernet import Fernet
from backend import store
from fastapi import HTTPException
from backend.main import (RatingInput, community_ratings, create_rating, delete_rating,
                          my_ratings, moderate_rating, rating_summary, update_rating)


class LocationRatingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.dbpatch=patch.object(store,'DB_PATH',Path(self.tmp.name)/'db.sqlite');self.dbpatch.start()
        self.keypatch=patch.dict(os.environ,{store.ENCRYPTION_ENV:Fernet.generate_key().decode()});self.keypatch.start();store.initialize()
        with store.connect() as db:
            db.execute("INSERT INTO users(id,username,password_hash,created_at) VALUES(1,'one','x',?)",(store.now(),))
            db.execute("INSERT INTO users(id,username,password_hash,created_at) VALUES(2,'two','x',?)",(store.now(),))
    def tearDown(self):self.keypatch.stop();self.dbpatch.stop();self.tmp.cleanup()

    def test_selected_area_ratings_return_only_unverified_aggregate_context(self):
        first=create_rating(RatingInput(latitude=12.97,longitude=77.59,rating=5,note='private text A'),user_id=1)
        second=create_rating(RatingInput(latitude=12.9705,longitude=77.5905,rating=3,note='private text B'),user_id=2)
        with store.connect() as db:
            db.execute("UPDATE ratings SET moderation_status='approved' WHERE id IN (?,?)",(first['id'],second['id']))
        summary=rating_summary(12.97,77.59)
        self.assertEqual(summary['count'],2);self.assertEqual(summary['average_rating'],4)
        self.assertIn('do not alter route scoring',summary['meaning'])
        self.assertNotIn('private text',str(summary))
        with store.connect() as db:
            rows=db.execute('SELECT note,note_ciphertext FROM ratings').fetchall()
        self.assertTrue(all(row['note']=='' and 'private text' not in row['note_ciphertext'] for row in rows))

    def test_owner_feedback_lifecycle_and_public_moderation(self):
        body=RatingInput(latitude=12.97,longitude=77.59,rating=4,note='Helpful public context',location_label='Central park',lighting='good',footpath='poor')
        created=create_rating(body,user_id=1);self.assertEqual(created['visibility'],'pending_review')
        self.assertEqual(len(my_ratings(1)),1);self.assertEqual(my_ratings(2),[])
        self.assertEqual(community_ratings()['count'],0)
        with self.assertRaises(HTTPException):update_rating(created['id'],body,user_id=2)
        approved=moderate_rating(created['id'],{'status':'approved','reviewer_notes':'internal only'},user_id=1)
        self.assertEqual(approved['visibility'],'approved')
        public=community_ratings();self.assertEqual(public['count'],1)
        self.assertEqual(public['entries'][0]['comment'],'Helpful public context')
        self.assertNotIn('reviewer_notes',str(public));self.assertNotIn('latitude":12.97',str(public))
        changed=RatingInput(latitude=12.98,longitude=77.58,rating=2,note='Updated feedback',crowd='moderate')
        update_rating(created['id'],changed,user_id=1)
        self.assertEqual(my_ratings(1)[0]['visibility'],'pending_review')
        with self.assertRaises(HTTPException):delete_rating(created['id'],user_id=2)
        self.assertTrue(delete_rating(created['id'],user_id=1)['deleted'])

    def test_feedback_requires_account_and_comment_excludes_identifiers(self):
        with self.assertRaises(HTTPException):create_rating(RatingInput(latitude=12.97,longitude=77.59,rating=4),user_id=None)
        with self.assertRaises(HTTPException):create_rating(RatingInput(latitude=12.97,longitude=77.59,rating=4,note='Call me at +1 555 123 4567'),user_id=1)
        created=create_rating(RatingInput(latitude=12.97,longitude=77.59,rating=4,location_label='No 25 2nd Main Road'),user_id=1)
        self.assertEqual(my_ratings(1)[0]['location'],'Selected map area')


if __name__=='__main__':unittest.main()
