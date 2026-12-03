"""Optional OSRM-compatible walking provider fallback for graph misses."""
from __future__ import annotations

import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


DEFAULT_VALHALLA_URL = "https://valhalla1.openstreetmap.de/route"


class ExternalRoutingUnavailable(RuntimeError):
    pass


def configured() -> bool:
    # The public pedestrian demo provides a no-key fallback for the local
    # SafeWalk demonstrator. Deployments should set their own managed endpoint.
    return True


def _decode_polyline6(encoded: str) -> list[list[float]]:
    if not isinstance(encoded,str) or not encoded or len(encoded)>2_000_000:
        raise ExternalRoutingUnavailable("The pedestrian provider returned an invalid route shape.")
    points=[];lat=lon=index=0;factor=1_000_000
    while index<len(encoded):
        deltas=[]
        for _ in range(2):
            result=shift=0
            while True:
                if index>=len(encoded):raise ExternalRoutingUnavailable("The pedestrian provider returned an incomplete route shape.")
                byte=ord(encoded[index])-63;index+=1
                if byte<0 or byte>63:raise ExternalRoutingUnavailable("The pedestrian provider returned an invalid route shape.")
                result|=(byte&0x1f)<<shift;shift+=5
                if byte<0x20:break
                if shift>35:raise ExternalRoutingUnavailable("The pedestrian provider returned an invalid route shape.")
            deltas.append(~(result>>1) if result&1 else result>>1)
        lat+=deltas[0];lon+=deltas[1]
        point=[lon/factor,lat/factor]
        if not (-180<=point[0]<=180 and -90<=point[1]<=90):raise ExternalRoutingUnavailable("The pedestrian provider returned out-of-range coordinates.")
        points.append(point)
        if len(points)>100_000:raise ExternalRoutingUnavailable("The pedestrian provider returned an excessively detailed route.")
    if len(points)<2:raise ExternalRoutingUnavailable("The pedestrian provider returned no usable route geometry.")
    return points


def _calculate_valhalla(start: tuple[float,float],end: tuple[float,float],url: str) -> dict:
    payload={"locations":[{"lat":start[0],"lon":start[1],"type":"break"},{"lat":end[0],"lon":end[1],"type":"break"}],
             "costing":"pedestrian","units":"kilometers","language":"en-US"}
    request=Request(url,data=json.dumps(payload,separators=(",",":")).encode(),method="POST",
                    headers={"Accept":"application/json","Content-Type":"application/json","User-Agent":"SafeWalk AI local demonstrator",
                             "X-Client-Id":os.getenv("SAFEWALK_ROUTING_CLIENT_ID","SafeWalkAI-local-demo")})
    try:
        with urlopen(request,timeout=15) as response:
            if getattr(response,"status",200)<200 or response.status>=300:
                raise ExternalRoutingUnavailable("The pedestrian map service returned an error.")
            result=json.loads(response.read(4_000_000))
    except (HTTPError,URLError,TimeoutError,OSError,ValueError) as exc:
        raise ExternalRoutingUnavailable("The pedestrian map service is unavailable. Try again or choose points on the local map.") from exc
    trip=result.get("trip") if isinstance(result,dict) else None
    summary=trip.get("summary") if isinstance(trip,dict) else None
    legs=trip.get("legs") if isinstance(trip,dict) else None
    if not isinstance(summary,dict) or not isinstance(legs,list) or not legs:
        message=(result.get("error") or result.get("status_message")) if isinstance(result,dict) else None
        raise ExternalRoutingUnavailable(str(message)[:240] if message else "The pedestrian map service found no walking route.")
    coordinates=[]
    try:
        for leg in legs:
            coordinates.extend(_decode_polyline6(leg.get("shape")))
        distance=float(summary["length"])*1000
        duration=float(summary["time"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ExternalRoutingUnavailable("The pedestrian map service returned incomplete route metrics.") from exc
    if len(coordinates)<2 or not math.isfinite(distance) or distance<=0 or not math.isfinite(duration) or duration<0:
        raise ExternalRoutingUnavailable("The pedestrian map service returned invalid route geometry or metrics.")
    route={"distance_m":round(distance,1),"estimated_minutes":max(1,math.ceil(duration/60)),"coordinates":coordinates,
           "geometry":{"type":"LineString","coordinates":coordinates},"preference":"external_pedestrian",
           "label":"External pedestrian route","reason":"Walking-access route and metrics returned by OpenStreetMap-based Valhalla.",
           "provider":"Valhalla pedestrian routing"}
    return {"route":route,"routes":[route],"alternatives":[],"recommendation":{"recommended_route_index":0,
            "meaning":"Only the external pedestrian provider's returned route is shown; SafeWalk did not create alternatives."},
            "algorithm":"external_valhalla_pedestrian","routing_engine":"Valhalla pedestrian routing","offline_data":False,
            "provider":"Valhalla pedestrian routing","external_provider":True}


def calculate(start: tuple[float, float], end: tuple[float, float]) -> dict:
    """Call a pedestrian router; only return geometry and metrics it supplied."""
    if (len(start)!=2 or len(end)!=2 or any(not math.isfinite(float(value)) for value in (*start,*end))
            or not -90<=float(start[0])<=90 or not -90<=float(end[0])<=90
            or not -180<=float(start[1])<=180 or not -180<=float(end[1])<=180):
        raise ExternalRoutingUnavailable("Selected route coordinates are invalid.")
    base=os.getenv("SAFEWALK_ROUTING_URL", "").strip().rstrip("/")
    provider=os.getenv("SAFEWALK_ROUTING_PROVIDER", "").strip().casefold()
    if not base or provider=="valhalla" or base.endswith("/route"):
        return _calculate_valhalla(start,end,base or DEFAULT_VALHALLA_URL)
    # OSRM orders coordinates longitude,latitude and returns GeoJSON geometry.
    coords=f"{start[1]},{start[0]};{end[1]},{end[0]}"
    url=f"{base}/{quote(coords,safe=',;')}?overview=full&geometries=geojson&steps=false"
    api_key=os.getenv("SAFEWALK_ROUTING_API_KEY", "").strip()
    if api_key:
        url+=f"&access_token={quote(api_key,safe='')}"
    request=Request(url,headers={"Accept":"application/json","User-Agent":"SafeWalk/1.0 walking route"})
    try:
        with urlopen(request,timeout=8) as response:
            if getattr(response,"status",200)<200 or response.status>=300:
                raise ExternalRoutingUnavailable("The configured walking routing service returned an error.")
            payload=json.loads(response.read(2_000_000))
    except (HTTPError,URLError,TimeoutError,OSError,ValueError) as exc:
        raise ExternalRoutingUnavailable("The configured walking routing service is unavailable.") from exc
    routes=payload.get("routes") if isinstance(payload,dict) else None
    route=routes[0] if routes else None
    geometry=route.get("geometry") if isinstance(route,dict) else None
    coordinates=geometry.get("coordinates") if isinstance(geometry,dict) else None
    if not isinstance(payload,dict) or payload.get("code")!="Ok" or not isinstance(coordinates,list) or len(coordinates)<2:
        raise ExternalRoutingUnavailable("The configured routing service found no walking route.")
    valid=[]
    for point in coordinates:
        if not isinstance(point,list) or len(point)<2: continue
        try: lon,lat=float(point[0]),float(point[1])
        except (TypeError,ValueError): continue
        if math.isfinite(lat) and math.isfinite(lon) and -90<=lat<=90 and -180<=lon<=180:
            valid.append([lon,lat])
    if len(valid)<2:
        raise ExternalRoutingUnavailable("The configured routing service returned invalid road geometry.")
    try: distance=float(route["distance"]); duration=float(route["duration"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ExternalRoutingUnavailable("The configured routing service omitted route distance or duration.") from exc
    if not math.isfinite(distance) or distance<=0 or not math.isfinite(duration) or duration<0:
        raise ExternalRoutingUnavailable("The configured routing service returned invalid route metrics.")
    minutes=max(1,math.ceil(duration/60))
    item={"distance_m":round(distance,1),"estimated_minutes":minutes,"coordinates":valid,
          "geometry":{"type":"LineString","coordinates":valid},"preference":"external_walking",
          "label":"Walking route","reason":"Road route and metrics returned by the configured external walking provider.",
          "provider":"configured OSRM-compatible service"}
    return {"route":item,"routes":[item],"alternatives":[],"recommendation":{"recommended_route_index":0,
            "meaning":"Only the configured provider's returned walking route is shown; SafeWalk did not create alternatives."},
            "algorithm":"configured_external_provider","routing_engine":"OSRM-compatible walking provider",
            "offline_data":False,"provider":"configured OSRM-compatible service"}
