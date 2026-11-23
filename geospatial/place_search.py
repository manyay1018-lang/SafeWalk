"""Local facility search with a fair-use Photon fallback for place names."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PHOTON_URL = os.getenv("SAFEWALK_PLACE_SEARCH_URL", "https://photon.komoot.io/api/")
PHOTON_USER_AGENT = os.getenv("SAFEWALK_PLACE_SEARCH_USER_AGENT", "SafeWalkAI/0.1 (OpenStreetMap place search)")
_provider_lock = threading.Lock()
_last_provider_request = 0.0


def _local_matches(query: str, road_db: Path, limit: int) -> list[dict]:
    if not road_db.exists():
        return []
    import sqlite3

    words = [word for word in query.strip().split() if len(word) > 1]
    if not words:
        return []
    try:
        with closing(sqlite3.connect(road_db)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone():
                return []
            where = " AND ".join("lower(name || ' ' || category) LIKE ? ESCAPE '!'" for _ in words)
            escaped = ["%" + word.lower().replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%" for word in words]
            rows = db.execute(
                f"SELECT id,category,name,lat,lon,osm_type FROM facilities WHERE {where} ORDER BY name LIMIT ?",
                (*escaped, limit),
            ).fetchall()
    except (OSError, sqlite3.Error):
        return []
    return [
        {"id": str(row[0]), "name": row[2] or row[1],
         "address": f"{row[1].replace('_', ' ').title()} · full address not available in offline cache",
         "latitude": float(row[3]), "longitude": float(row[4]), "source": "local OpenStreetMap cache"}
        for row in rows
    ]


def _graph_center(road_db: Path) -> tuple[float, float] | None:
    import sqlite3
    try:
        with closing(sqlite3.connect(road_db)) as db:
            row = db.execute("SELECT AVG(lat),AVG(lon) FROM nodes").fetchone()
        if row and row[0] is not None and row[1] is not None:
            return float(row[0]), float(row[1])
    except (OSError, sqlite3.Error):
        pass
    return None


def _photon_matches(query: str, limit: int, location_bias: tuple[float, float] | None = None) -> list[dict]:
    values = {"q": query, "limit": limit, "lang": "en"}
    if location_bias:
        values.update({"lat": location_bias[0], "lon": location_bias[1]})
    payload = _photon_json(PHOTON_URL, values)
    items = []
    for feature in payload.get("features", []):
        item = _feature_place(feature)
        if item:
            items.append(item)
    return items


def _photon_json(url: str, values: dict) -> dict:
    global _last_provider_request
    params = urlencode(values)
    request = Request(f"{url}?{params}", headers={"User-Agent": PHOTON_USER_AGENT, "Accept": "application/geo+json, application/json"})
    # The public Photon instance is community-operated. Keep all provider requests to at most one per second per process.
    with _provider_lock:
        wait = 1.0 - (time.monotonic() - _last_provider_request)
        if wait > 0:
            time.sleep(wait)
        _last_provider_request = time.monotonic()
        with urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))


def _feature_place(feature: dict) -> dict | None:
    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates") or []
    props = feature.get("properties") or {}
    if geometry.get("type") != "Point" or len(coordinates) < 2:
        return None
    try:
        lon, lat = float(coordinates[0]), float(coordinates[1])
    except (TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    name = str(props.get("name") or "").strip()
    address_parts = [props.get(key) for key in ("housenumber", "street", "district", "city", "state", "postcode", "country")]
    address = ", ".join(str(part).strip() for part in address_parts if part)
    display_name = name or address
    if not display_name:
        return None
    return {"id": f"photon:{props.get('osm_type', '')}:{props.get('osm_id', '')}:{lat:.6f}:{lon:.6f}",
            "name": display_name, "address": address or "Address details were not supplied by the place provider",
            "latitude": lat, "longitude": lon, "source": "OpenStreetMap Photon"}


def reverse_geocode(latitude: float, longitude: float, road_db: Path) -> dict:
    """Name a selected pin while preserving its actual point; fall back transparently."""
    fallback = {"name": "Pinned location", "address": f"Approximate pin coordinates {latitude:.3f}, {longitude:.3f} · address lookup unavailable",
                "latitude": latitude, "longitude": longitude, "source": "selected map pin", "fallback": True}
    try:
        import sqlite3
        with closing(sqlite3.connect(road_db)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone():
                rows = db.execute("SELECT id,category,name,lat,lon FROM facilities WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                                  (latitude-.0015, latitude+.0015, longitude-.0015, longitude+.0015)).fetchall()
            else:
                rows = []
        nearby = []
        for row in rows:
            distance = math.hypot((float(row[4])-longitude)*111.32*math.cos(math.radians(latitude)), (float(row[3])-latitude)*110.57)
            if distance <= .1:
                nearby.append((distance, row))
        if nearby:
            _, row = min(nearby, key=lambda item: item[0])
            return {"status": "local", "name": row[2] or row[1],
                    "address": f"{row[1].replace('_', ' ').title()} · full address not available in offline cache",
                    "latitude": latitude, "longitude": longitude, "source": "local OpenStreetMap cache", "fallback": False}
    except Exception:
        pass
    try:
        endpoint = PHOTON_URL.rstrip("/")
        if endpoint.endswith("/api"):
            endpoint = endpoint[:-4]
        payload = _photon_json(f"{endpoint}/reverse", {"lat": latitude, "lon": longitude, "lang": "en"})
        matches = [_feature_place(feature) for feature in payload.get("features", [])]
        place = next((item for item in matches if item), None)
        if place:
            return {"status": "online", "name": place["name"], "address": place["address"],
                    "latitude": latitude, "longitude": longitude, "source": "OpenStreetMap Photon", "fallback": False}
        fallback["address"] = f"Approximate pin coordinates {latitude:.3f}, {longitude:.3f} · no address result"
        return {"status": "no_address", **fallback}
    except Exception:
        return {"status": "provider_unavailable", **fallback}


def search_places(query: str, road_db: Path, limit: int = 8, provider_search=None, local_only: bool = False) -> dict:
    cleaned = " ".join(query.split())
    if len(cleaned) < 2:
        return {"items": [], "status": "query_too_short", "message": "Enter at least two characters to search."}
    limit = max(1, min(int(limit), 10))
    local = _local_matches(cleaned, road_db, limit)
    # Local matches work offline. Only fall back remotely when the local map has no match.
    if local:
        return {"items": local, "status": "local", "message": "Showing places from this device's offline OSM cache.", "offline_data": True}
    if local_only:
        return {"items": [], "status": "not_found_local", "message": "This place is not in the offline map. Choose current location or try a broader place name."}
    if len(cleaned) < 3:
        return {"items": [], "status": "query_too_short", "message": "Type at least three characters for online place search."}
    try:
        matches = provider_search(cleaned, limit) if provider_search else _photon_matches(cleaned, limit, _graph_center(road_db))
    except Exception:
        return {"items": [], "status": "provider_unavailable",
                "message": "This place is not in the offline cache and online place search is unavailable. Check the spelling or try again later."}
    if not matches:
        return {"items": [], "status": "not_found", "message": "No matching place was found. Try a fuller place name or address."}
    return {"items": matches[:limit], "status": "online", "message": "Online results from OpenStreetMap Photon. Select the matching place before routing."}
