"""Transit-provider boundary and honest nearby-stop discovery."""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol


class TransitProvider(Protocol):
    """A future provider must return sourced itineraries, never inferred transit legs."""

    name: str

    def plan(self, origin: tuple[float, float], destination: tuple[float, float], mode: str) -> dict:
        """Return provider-backed itinerary data and its source/coverage metadata."""
        ...


def _kind(name: str) -> str:
    value = name.casefold()
    if any(term in value for term in ("metro", "purple line", "green line", "namm metro")):
        return "metro"
    if any(term in value for term in ("bus", "bmtc", "ksrtc")):
        return "bus"
    return "unclassified"


def nearby_transit_places(latitude: float, longitude: float, mode: str, road_db: Path,
                          radius_km: float = 3.0, limit: int = 4) -> list[dict]:
    """Return nearby OSM public-transport features, clearly classified by mapped name only."""
    if not road_db.exists():
        return []
    try:
        with closing(sqlite3.connect(road_db)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone():
                return []
            rows = db.execute(
                "SELECT id,category,name,lat,lon FROM facilities WHERE category='public_transport' "
                "AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                (latitude-radius_km/110, latitude+radius_km/110,
                 longitude-radius_km/(110*max(.2,math.cos(math.radians(latitude)))),
                 longitude+radius_km/(110*max(.2,math.cos(math.radians(latitude))))),
            ).fetchall()
    except sqlite3.Error:
        return []
    candidates = []
    for row in rows:
        distance = math.hypot((row[4]-longitude)*111.32*math.cos(math.radians(latitude)),
                              (row[3]-latitude)*110.57)
        kind = _kind(row[2] or "")
        if distance > radius_km or (mode in {"bus", "metro"} and kind not in {mode, "unclassified"}):
            continue
        candidates.append({"id": str(row[0]), "name": row[2], "latitude": float(row[3]),
                           "longitude": float(row[4]), "distance_km": round(distance, 2),
                           "mapped_type": kind, "source": "OpenStreetMap local cache"})
    candidates.sort(key=lambda item: item["distance_km"])
    classified = [item for item in candidates if item["mapped_type"] != "unclassified"]
    return (classified or candidates)[:limit]
