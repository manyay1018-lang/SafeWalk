import json
import os
import unittest
from unittest.mock import patch

from geospatial.external_routing import ExternalRoutingUnavailable, calculate


class FakeResponse:
    status=200
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def read(self,limit):
        return json.dumps({"code":"Ok","routes":[{"distance":2100.5,"duration":1500,"geometry":{"type":"LineString","coordinates":[[77.6,12.9],[77.61,12.91],[77.62,12.92]]}}]}).encode()


class ValhallaResponse(FakeResponse):
    def read(self,limit):
        return json.dumps({"trip":{"summary":{"length":2.1,"time":1500},"legs":[{"shape":encode_polyline6([(12.9,77.6),(12.91,77.61),(12.92,77.62)])}]}}).encode()


def encode_polyline6(points):
    output=[];last_lat=last_lon=0
    for lat,lon in points:
        scaled_lat,scaled_lon=round(lat*1e6),round(lon*1e6)
        for delta in (scaled_lat-last_lat,scaled_lon-last_lon):
            value=~(delta<<1) if delta<0 else delta<<1
            while value>=0x20:output.append(chr((0x20|(value&0x1f))+63));value>>=5
            output.append(chr(value+63))
        last_lat,last_lon=scaled_lat,scaled_lon
    return ''.join(output)


class ExternalRoutingTests(unittest.TestCase):
    def test_default_valhalla_uses_pedestrian_costing_and_real_returned_geometry(self):
        with patch.dict(os.environ,{"SAFEWALK_ROUTING_URL":"","SAFEWALK_ROUTING_PROVIDER":""}):
            with patch('geospatial.external_routing.urlopen',return_value=ValhallaResponse()) as request:
                result=calculate((12.9,77.6),(12.92,77.62))
        sent=json.loads(request.call_args.args[0].data)
        self.assertEqual(sent['costing'],'pedestrian')
        self.assertEqual(sent['locations'][0],{'lat':12.9,'lon':77.6,'type':'break'})
        self.assertEqual(request.call_args.args[0].headers['X-client-id'],'SafeWalkAI-local-demo')
        self.assertEqual(result['provider'],'Valhalla pedestrian routing')
        self.assertEqual(result['routes'][0]['coordinates'],[[77.6,12.9],[77.61,12.91],[77.62,12.92]])
        self.assertEqual(result['routes'][0]['distance_m'],2100)

    def test_configured_provider_returns_its_real_road_geometry_and_metrics(self):
        with patch.dict(os.environ,{"SAFEWALK_ROUTING_URL":"https://router.example/route/v1/foot","SAFEWALK_ROUTING_API_KEY":"test-key"}):
            with patch('geospatial.external_routing.urlopen',return_value=FakeResponse()) as request:
                result=calculate((12.9,77.6),(12.92,77.62))
        url=request.call_args.args[0].full_url
        self.assertIn('77.6,12.9;77.62,12.92',url);self.assertIn('access_token=test-key',url)
        self.assertEqual(result['routes'][0]['coordinates'],[[77.6,12.9],[77.61,12.91],[77.62,12.92]])
        self.assertEqual(result['route']['distance_m'],2100.5);self.assertEqual(result['route']['estimated_minutes'],25)
        self.assertFalse(result['offline_data'])

    def test_provider_error_does_not_fabricate_geometry_or_eta(self):
        bad=FakeResponse();bad.read=lambda limit:b'{"code":"NoRoute","routes":[]}'
        with patch.dict(os.environ,{"SAFEWALK_ROUTING_URL":"https://router.example/route/v1/foot"}):
            with patch('geospatial.external_routing.urlopen',return_value=bad):
                with self.assertRaises(ExternalRoutingUnavailable): calculate((12.9,77.6),(12.92,77.62))


if __name__=='__main__': unittest.main()
