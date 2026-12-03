import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from backend import main
from geospatial.import_facilities import address_from_tags, category


class FacilitySearchTests(unittest.TestCase):
    def test_osm_facility_types_keep_distinct_health_and_public_place_categories(self):
        self.assertEqual(category({"amenity": "hospital"}), "hospital")
        self.assertEqual(category({"amenity": "clinic"}), "clinic")
        self.assertEqual(category({"amenity": "doctors"}), "doctors")
        self.assertEqual(category({"amenity": "toilets"}), "public_toilet")
        self.assertEqual(category({"amenity": "cafe"}), "cafe")
        self.assertEqual(category({"amenity": "bench"}), "waiting_place")
        self.assertEqual(category({"shop": "chemist"}), "pharmacy")

    def test_address_import_uses_only_supplied_osm_address_tags(self):
        self.assertEqual(address_from_tags({"addr:housenumber": "12", "addr:street": "Main Road"}), "12, Main Road")
        self.assertEqual(address_from_tags({"name": "Sample Hospital"}), "")

    def test_api_category_and_text_filters_return_real_cached_addresses(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roads.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE facilities(id TEXT,category TEXT,name TEXT,lat REAL,lon REAL,osm_type TEXT,address TEXT,transport_type TEXT)")
                db.executemany("INSERT INTO facilities VALUES(?,?,?,?,?,?,?,?)", [
                    ("clinic-1", "clinic", "Community Clinic", 12.97, 77.59, "node", "14 Main Road", ""),
                    ("hospital-1", "hospital", "General Hospital", 12.97, 77.59, "node", "", ""),
                ])
                db.commit()
            with patch.object(main, "ROAD_DB_PATH", path):
                result = main.facilities(12.97, 77.59, radius_km=3, category="clinic", q="main road")
            self.assertEqual(len(result["items"]), 1)
            self.assertEqual(result["items"][0]["address"], "14 Main Road")
            self.assertEqual(result["items"][0]["category"], "clinic")

    def test_location_is_required_for_facility_and_condition_search_endpoints(self):
        schema = main.app.openapi()["paths"]
        for path in ("/api/facilities", "/api/condition", "/api/assistant"):
            parameters = {item["name"]: item for item in schema[path]["get"]["parameters"]}
            self.assertTrue(parameters["latitude"]["required"], path)
            self.assertTrue(parameters["longitude"]["required"], path)


if __name__ == "__main__":
    unittest.main()
