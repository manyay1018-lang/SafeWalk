import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from backend import main as app


class RouteFallbackTests(unittest.TestCase):
    def test_route_outside_cached_graph_uses_configured_real_provider_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph=Path(tmp)/'roads.sqlite';graph.touch()
            provider={"routes":[{"distance_m":850,"estimated_minutes":12,"coordinates":[[-0.12,51.5],[-0.121,51.501]]}],"alternatives":[],"recommendation":{"recommended_route_index":0},"offline_data":False}
            with patch.object(app,'ROAD_DB_PATH',graph),patch('geospatial.routing.calculate_routes',side_effect=ValueError('outside graph')),patch('geospatial.external_routing.calculate',return_value=provider):
                result=app.route(51.5,-0.12,51.501,-0.121,external_routing_consent=True)
        self.assertEqual(result['routes'][0]['coordinates'],[[-0.12,51.5],[-0.121,51.501]])
        self.assertFalse(result['offline_data'])

    def test_graph_miss_requires_explicit_consent_before_external_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph=Path(tmp)/'roads.sqlite';graph.touch()
            with patch.object(app,'ROAD_DB_PATH',graph),patch('geospatial.routing.calculate_routes',side_effect=ValueError('outside graph')):
                with self.assertRaises(HTTPException) as raised:app.route(51.5,-0.12,51.501,-0.121)
        self.assertEqual(raised.exception.status_code,409)
        self.assertIn('Confirm to continue',raised.exception.detail)


if __name__=='__main__':unittest.main()
