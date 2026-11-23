import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from backend import main as api
from geospatial.transit import nearby_transit_places


class TransitModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.road_db = Path(self.temp.name) / "roads.sqlite"
        with closing(sqlite3.connect(self.road_db)) as db:
            db.execute("CREATE TABLE facilities(id TEXT,category TEXT,name TEXT,lat REAL,lon REAL,osm_type TEXT)")
            db.executemany("INSERT INTO facilities VALUES(?,?,?,?,?,?)", [
                ("bus-1", "public_transport", "Sample Bus Stop", 12.9705, 77.5905, "node"),
                ("metro-1", "public_transport", "Sample Metro Station", 12.9710, 77.5910, "node"),
            ])
            db.commit()

    def tearDown(self):
        self.temp.cleanup()

    def test_nearby_transit_names_are_classified_without_claiming_live_service(self):
        bus = nearby_transit_places(12.97, 77.59, "bus", self.road_db)
        metro = nearby_transit_places(12.97, 77.59, "metro", self.road_db)
        self.assertEqual(bus[0]["mapped_type"], "bus")
        self.assertEqual(metro[0]["mapped_type"], "metro")
        self.assertTrue(all(item["source"] == "OpenStreetMap local cache" for item in bus+metro))

    def test_selectable_transit_mode_returns_only_explicit_walking_fallback(self):
        walk = {"routes": [{"distance_m": 1000, "estimated_minutes": 13}], "route": {"distance_m": 1000}}
        with patch.object(api, "ROAD_DB_PATH", self.road_db), \
             patch("geospatial.routing.calculate_routes", return_value=walk):
            result = api.route(12.97, 77.59, 12.98, 77.60, mode="metro")
        self.assertFalse(result["transit_available"])
        self.assertEqual(result["provider_status"], "not_configured")
        self.assertIn("did not create a transit itinerary", result["message"])
        self.assertEqual(result["walking_options"], walk["routes"])
        self.assertNotIn("fares", result)
        self.assertNotIn("transit_itinerary", result)


if __name__ == "__main__":
    unittest.main()
