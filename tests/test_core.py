import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from applied_ml.condition_model import anomaly_detection, condition_score, cluster_reports
from backend import store
from backend.main import report_heatmap
from backend.kafka_pipeline import _decode_event, process_report
from geospatial.import_roads import features
from geospatial.routing import _observation_cost, calculate_routes


class CoreTests(unittest.TestCase):
    def test_password_hash_roundtrip(self):
        encoded = store.hash_password("correct horse battery")
        self.assertTrue(store.verify_password("correct horse battery", encoded))
        self.assertFalse(store.verify_password("wrong", encoded))

    def test_condition_is_environmental_and_uncertainty_aware(self):
        self.assertIsNone(condition_score([])["score"])
        rows = [{"severity": 5, "observation_kind": "environmental"},
                {"severity": 1, "observation_kind": "crime_report"}]
        result = condition_score(rows)
        self.assertEqual(result["n"], 1)
        self.assertIn("not", result["meaning"])

    def test_condition_score_uses_review_and_independent_confirmation_signals(self):
        reports=[{"severity":1,"observation_kind":"environmental","verification_status":"unverified"},
                 {"severity":5,"observation_kind":"environmental","verification_status":"verified","confirmation_count":2},
                 {"severity":5,"observation_kind":"environmental","verification_status":"rejected"}]
        result=condition_score(reports)
        self.assertEqual(result["n"],2)
        self.assertEqual(result["independent_confirmations"],2)
        self.assertLess(result["score"],50)

    def test_environmental_observation_changes_route_cost(self):
        coordinates=(77.5900,12.9700,77.5910,12.9700)
        reports={(int(12.9700/.002),int(77.5905/.002)):[(12.9700,77.5905,5)]}
        self.assertGreater(_observation_cost(coordinates,100,reports),0)

    def test_spatial_dbscan_prototype(self):
        reports=[{"latitude":12.9700,"longitude":77.5900},{"latitude":12.9702,"longitude":77.5902},
                 {"latitude":12.9701,"longitude":77.5901},{"latitude":13.1,"longitude":77.7}]
        result=cluster_reports(reports,eps=0.1,min_samples=3)
        self.assertEqual(result["clusters"][0]["count"],3)
        self.assertEqual(result["noise"],1)

    def test_spatial_anomaly_candidates_need_cluster_context(self):
        reports=[{"report_id":str(i),"latitude":12.9700+i*.0001,"longitude":77.5900+i*.0001,"category":"pothole","severity":2} for i in range(3)]
        reports.extend([{"report_id":"far-1","latitude":13.10,"longitude":77.70,"category":"flooding","severity":5},
                        {"report_id":"far-2","latitude":12.80,"longitude":77.40,"category":"damage","severity":4}])
        result=anomaly_detection(reports,eps_km=.5,min_samples=3)
        self.assertEqual(result["status"],"review_candidates")
        self.assertEqual(len(result["candidates"]),2)

    def test_streaming_geojson_reader(self):
        # Tiny synthetic parser fixture only; no training data or performance claim.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roads.geojson"
            path.write_text(json.dumps({"type":"FeatureCollection","features":[{"type":"Feature","properties":{"u":1},"geometry":None},{"type":"Feature","properties":{"u":2},"geometry":None}]}), encoding="utf-8")
            self.assertEqual(len(list(features(path, chunk_size=16))), 2)

    def test_kafka_event_validation_and_idempotence(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(store,"DB_PATH",Path(directory)/"events.db"):
                store.initialize()
                event={"report_id":"event-test","category":"pothole","latitude":12.97,"longitude":77.59,"severity":3}
                process_report(event)
                process_report(event)
                with store.connect() as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM stream_events").fetchone()[0],1)
                    self.assertEqual(db.execute("SELECT sync_status FROM reports WHERE id='event-test'").fetchone()[0],"kafka_processed")
                with self.assertRaises(ValueError):
                    process_report({"report_id":"bad","category":"x","latitude":999,"longitude":1})
                with self.assertRaises(ValueError):
                    process_report({"report_id":"private-stream","category":"harassment","latitude":12.97,"longitude":77.59,"observation_kind":"crime_report"})
        self.assertIn("_decode_error", _decode_event(b"not-json"))

    def test_report_heatmap_aggregates_environmental_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(store,"DB_PATH",Path(directory)/"reports.db"):
                store.initialize()
                with store.connect() as db:
                    stamp=store.now()
                    db.execute("INSERT INTO reports(id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?)",("heat-1","flooding","test",12.971,77.594,4,stamp,stamp,"environmental"))
                    db.execute("INSERT INTO reports(id,category,description,latitude,longitude,severity,observed_at,created_at,observation_kind) VALUES(?,?,?,?,?,?,?,?,?)",("heat-2","crime","test",12.972,77.595,5,stamp,stamp,"crime_report"))
                result=report_heatmap()
                self.assertEqual(result["reports"],1)
                self.assertEqual(result["cells"][0]["count"],1)

    def test_route_over_local_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roads.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL); CREATE TABLE edges(u INTEGER,v INTEGER,highway TEXT,length REAL,lon1 REAL,lat1 REAL,lon2 REAL,lat2 REAL);")
                db.executemany("INSERT INTO nodes VALUES(?,?,?)",[(1,77.59,12.97),(2,77.60,12.97),(3,77.61,12.97)])
                db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)",[(1,2,"residential",900,77.59,12.97,77.60,12.97),(2,3,"footway",900,77.60,12.97,77.61,12.97)])
                db.commit()
            route = calculate_routes(path,(12.97,77.59),(12.97,77.61))
            self.assertEqual(route["algorithm"],"Dijkstra")
            self.assertGreater(route["route"]["distance_m"],0)
            self.assertLess(route["route"]["distance_m"],3000)
            self.assertIn("not labeled safe",route["route"]["assessment"])

    def test_route_alternatives_and_parallel_edge_costs_match_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route-options.sqlite"
            nodes = [(1,77.590,12.970),(2,77.591,12.970),
                     (3,77.590,12.971),(4,77.591,12.971)]
            edges = [
                (1,2,"footway",100,77.590,12.970,77.591,12.970),
                (1,2,"primary",100,77.590,12.970,77.591,12.970),
                (2,4,"residential",100,77.591,12.970,77.591,12.971),
                (1,3,"residential",150,77.590,12.970,77.590,12.971),
                (3,4,"residential",150,77.590,12.971,77.591,12.971),
            ]
            with closing(sqlite3.connect(path)) as db:
                db.executescript("CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL); CREATE TABLE edges(u INTEGER,v INTEGER,highway TEXT,length REAL,lon1 REAL,lat1 REAL,lon2 REAL,lat2 REAL);")
                db.executemany("INSERT INTO nodes VALUES(?,?,?)", nodes)
                db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)", edges)
                db.commit()
            route = calculate_routes(path,(12.970,77.590),(12.971,77.591),"main_roads")
            self.assertGreaterEqual(len(route["alternatives"]), 1)
            self.assertNotEqual(route["route"]["coordinates"], route["alternatives"][0]["coordinates"])
            self.assertIn("primary", route["route"]["mapped_road_class_distance_m"])
            self.assertEqual(route["route"]["mapped_road_class_coverage"], 1.0)

    def test_route_rejects_points_outside_cached_city_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"local-only.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL); CREATE TABLE edges(u INTEGER,v INTEGER,highway TEXT,length REAL,lon1 REAL,lat1 REAL,lon2 REAL,lat2 REAL);")
                db.executemany("INSERT INTO nodes VALUES(?,?,?)",[(1,77.59,12.97),(2,77.60,12.97)])
                db.execute("INSERT INTO edges VALUES(1,2,'residential',100,77.59,12.97,77.60,12.97)")
                db.commit()
            with self.assertRaisesRegex(ValueError,"outside the cached pedestrian graph coverage"):
                calculate_routes(path,(28.6139,77.2090),(28.6140,77.2100))


if __name__ == "__main__":
    unittest.main()
