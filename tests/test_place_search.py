import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

from geospatial.place_search import _graph_center, _photon_matches, reverse_geocode, search_places
from backend import main as api


class PlaceSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.road_db = Path(self.temp.name) / "roads.sqlite"
        with closing(sqlite3.connect(self.road_db)) as db:
            db.execute("CREATE TABLE facilities(id TEXT PRIMARY KEY,category TEXT,name TEXT,lat REAL,lon REAL,osm_type TEXT)")
            db.execute("INSERT INTO facilities VALUES(?,?,?,?,?,?)", ("local-1", "hospital", "Sample Clinic", 12.9, 77.6, "node"))
            db.commit()

    def tearDown(self):
        self.temp.cleanup()

    def test_local_facility_search_works_without_provider(self):
        result = search_places("Sample Clinic", self.road_db, provider_search=lambda *_: self.fail("offline local hit must not call provider"))
        self.assertEqual(result["status"], "local")
        self.assertEqual(result["items"][0]["name"], "Sample Clinic")
        self.assertEqual(result["items"][0]["latitude"], 12.9)

    def test_no_match_returns_clear_invalid_destination_result_without_coordinates(self):
        result = search_places("No Such Destination", self.road_db, provider_search=lambda *_: [])
        self.assertEqual(result["status"], "not_found")
        self.assertFalse(result["items"])
        self.assertIn("No matching place", result["message"])

    def test_provider_outage_is_not_reported_as_a_found_place(self):
        def unavailable(*_):
            raise OSError("offline")
        result = search_places("Some Address", self.road_db, provider_search=unavailable)
        self.assertEqual(result["status"], "provider_unavailable")
        self.assertEqual(result["items"], [])

    def test_private_location_lookup_can_be_limited_to_local_cache(self):
        result = search_places("Private Incident Address", self.road_db,
                               provider_search=lambda *_: self.fail("private report lookup must remain local"),
                               local_only=True)
        self.assertEqual(result["status"], "not_found_local")
        self.assertEqual(result["items"], [])

    def test_photon_bias_is_derived_from_the_road_graph(self):
        with closing(sqlite3.connect(self.road_db)) as db:
            db.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL)")
            db.executemany("INSERT INTO nodes VALUES(?,?,?)", [(1, 77.5, 12.8), (2, 77.7, 13.0)])
            db.commit()
        self.assertEqual(_graph_center(self.road_db), (12.9, 77.6))
        with patch.object(api, "ROAD_DB_PATH", self.road_db):
            config = api.map_config()
        self.assertEqual(config["center"], {"latitude": 12.9, "longitude": 77.6})
        self.assertIn("tile.openstreetmap.org", config["tile_url"])

    def test_reverse_geocode_uses_local_facility_name_but_preserves_selected_pin(self):
        result = reverse_geocode(12.9001, 77.6001, self.road_db)
        self.assertEqual(result["status"], "local")
        self.assertEqual(result["name"], "Sample Clinic")
        self.assertEqual(result["latitude"], 12.9001)
        self.assertEqual(result["longitude"], 77.6001)

    def test_reverse_geocode_provider_failure_returns_explicit_approximate_pin(self):
        with patch("geospatial.place_search._photon_json", side_effect=OSError("offline")):
            result = reverse_geocode(12.9012, 77.6123, self.road_db)
        self.assertEqual(result["status"], "provider_unavailable")
        self.assertTrue(result["fallback"])
        self.assertIn("12.901, 77.612", result["address"])
        self.assertEqual(result["latitude"], 12.9012)

    def test_photon_geojson_coordinates_and_address_are_parsed_from_provider(self):
        feature_collection = {"features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [77.59, 12.97]},
            "properties": {"name": "Example Metro", "street": "Station Road", "city": "Bengaluru", "osm_type": "N", "osm_id": 21}}]}
        class Response:
            def __enter__(self): return self
            def __exit__(self, *_): return None
            def read(self): return json.dumps(feature_collection).encode()
        with patch("geospatial.place_search.urlopen", return_value=Response()) as open_mock, patch("geospatial.place_search.time.sleep"):
            results = _photon_matches("Example Metro", 5, (12.9, 77.6))
        self.assertEqual(results[0]["name"], "Example Metro")
        self.assertEqual(results[0]["address"], "Station Road, Bengaluru")
        self.assertEqual(results[0]["latitude"], 12.97)
        self.assertEqual(results[0]["longitude"], 77.59)
        params = parse_qs(urlparse(open_mock.call_args.args[0].full_url).query)
        self.assertEqual(params["lat"], ["12.9"])
        self.assertEqual(params["lon"], ["77.6"])

    def test_selected_place_coordinates_are_sent_to_existing_route_engine(self):
        selected = search_places("Sample Clinic", self.road_db)["items"][0]
        with patch.object(api, "ROAD_DB_PATH", self.road_db), patch("geospatial.routing.calculate_routes", return_value={"routes": [{"distance_m": 640}]}) as routing:
            result = api.route(start_lat=12.89, start_lon=77.59,
                               end_lat=selected["latitude"], end_lon=selected["longitude"],
                               preference="balanced", mode="walking")
        self.assertEqual(result["routes"][0]["distance_m"], 640)
        args = routing.call_args.args
        self.assertEqual(args[1], (12.89, 77.59))
        self.assertEqual(args[2], (selected["latitude"], selected["longitude"]))


if __name__ == "__main__":
    unittest.main()
