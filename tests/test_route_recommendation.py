import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from backend import main as api, store
from geospatial.route_recommendation import attach_route_indicators, route_report_assessment
from geospatial.routing import calculate_routes


class RouteRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reports = self.root / "reports.sqlite"
        self.roads = self.root / "roads.sqlite"
        with closing(sqlite3.connect(self.reports)) as db:
            db.executescript("""CREATE TABLE reports(id TEXT,latitude REAL,longitude REAL,severity INTEGER,
                observed_at TEXT,created_at TEXT,verification_status TEXT,status TEXT,observation_kind TEXT);
                CREATE TABLE ratings(id TEXT,latitude REAL,longitude REAL,rating INTEGER,created_at TEXT);""")
        with closing(sqlite3.connect(self.roads)) as db:
            db.executescript("""CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL);
                CREATE TABLE edges(u INTEGER,v INTEGER,highway TEXT,length REAL,lon1 REAL,lat1 REAL,lon2 REAL,lat2 REAL);
                CREATE TABLE facilities(id TEXT,category TEXT,name TEXT,lat REAL,lon REAL,osm_type TEXT);""")
            db.executemany("INSERT INTO nodes VALUES(?,?,?)", [(1,77.590,12.970),(2,77.591,12.970),(3,77.592,12.970),(4,77.591,12.971)])
            db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)", [
                (1,2,"residential",100,77.590,12.970,77.591,12.970),
                (2,3,"residential",100,77.591,12.970,77.592,12.970),
                (1,4,"footway",160,77.590,12.970,77.591,12.971),
                (4,3,"footway",160,77.591,12.971,77.592,12.970)])
            db.execute("INSERT INTO facilities VALUES('h1','hospital','Fixture Clinic',12.9701,77.5905,'node')")
            db.commit()

    def tearDown(self):
        self.temp.cleanup()

    def report(self, ident, days, verified="verified", status="open", severity=5):
        stamp=(datetime.now(timezone.utc)-timedelta(days=days)).isoformat()
        with closing(sqlite3.connect(self.reports)) as db:
            db.execute("INSERT INTO reports VALUES(?,?,?,?,?,?,?,?,?)",(ident,12.970,77.591,severity,stamp,stamp,verified,status,"environmental"))
            db.commit()

    def route_fixture(self, distance=200):
        return {"coordinates":[[77.590,12.970],[77.592,12.970]],"distance_m":distance}

    def test_missing_and_unverified_reports_remain_unknown(self):
        self.report("unverified", 2, verified="unverified")
        result=route_report_assessment(self.route_fixture(),self.reports)
        self.assertIsNone(result["score"])
        self.assertEqual(result["nearby_unverified_reports"],1)
        self.assertIn("Missing reports do not mean",result["explanation"])

    def test_verified_reports_score_and_recency_decay(self):
        self.report("recent", 1)
        recent=route_report_assessment(self.route_fixture(),self.reports)
        with closing(sqlite3.connect(self.reports)) as db:
            db.execute("DELETE FROM reports")
            db.commit()
        self.report("old", 100)
        older=route_report_assessment(self.route_fixture(),self.reports)
        self.assertIsNotNone(recent["score"])
        self.assertGreater(recent["score"],older["score"])
        self.assertEqual(recent["verified_reports_used"],1)

    def test_outdated_resolved_and_conflicting_reports_do_not_reduce_uncertainty(self):
        self.report("stale", 220)
        self.report("unverified", 1, verified="unverified", severity=1)
        self.report("resolved", 1, status="resolved")
        result=route_report_assessment(self.route_fixture(),self.reports)
        self.assertIsNone(result["score"])
        self.assertEqual(result["nearby_outdated_reports"],1)

    def test_route_comparison_detour_cap_and_facilities(self):
        routes=[self.route_fixture(200),self.route_fixture(240),self.route_fixture(300)]
        routes[1]["coordinates"]=[[77.590,12.970],[77.591,12.970],[77.592,12.970]]
        routes[2]["coordinates"]=[[77.590,12.970],[77.591,12.971],[77.592,12.970]]
        self.report("near",1)
        recommendation=attach_route_indicators(routes,self.roads,self.reports)
        self.assertEqual(recommendation["status"],"evidence_limited_comparison")
        self.assertTrue(any(r["recommended"] for r in routes))
        self.assertEqual(routes[0]["nearby_facilities"][0]["opening_status"],"unknown")
        self.assertEqual(routes[0]["community_ratings"]["status"],"not_included")

    def test_graph_returns_limited_route_indicators_and_api_keeps_transit_contract(self):
        result=calculate_routes(self.roads,(12.970,77.590),(12.970,77.592),reports_db=self.reports)
        self.assertIn("recommendation",result)
        self.assertIsNone(result["route"]["route_risk"]["score"])
        with patch.object(api,"ROAD_DB_PATH",self.roads), patch.object(store,"DB_PATH",self.reports):
            transit=api.route(12.970,77.590,12.970,77.592,mode="bus")
        self.assertFalse(transit["transit_available"])
        self.assertIn("recommendation",transit)
        self.assertIn("walking_options",transit)
        self.assertTrue(all("nearby_facilities" in item for item in transit["walking_options"]))


if __name__ == "__main__":
    unittest.main()
