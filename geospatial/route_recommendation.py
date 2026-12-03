"""Evidence-limited route indicators and route-adjacent mapped facilities.

This module reports reviewed environmental conditions. It does not estimate
crime, harassment, or a person's overall safety.
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

REPORT_RADIUS_M = 100.0
FACILITY_RADIUS_M = 500.0


def _distance_m(a, b):
    lat = math.radians((a[1] + b[1]) / 2)
    return math.hypot((a[0] - b[0]) * 111320 * math.cos(lat),
                      (a[1] - b[1]) * 110540)


def _point_segment_distance(point, start, end):
    lat0 = math.radians(point[1])
    sx, sy = 111320 * math.cos(lat0), 110540
    px, py = 0.0, 0.0
    ax, ay = (start[0] - point[0]) * sx, (start[1] - point[1]) * sy
    bx, by = (end[0] - point[0]) * sx, (end[1] - point[1]) * sy
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, -((ax * dx) + (ay * dy)) / (dx * dx + dy * dy or 1)))
    return math.hypot(ax + t * dx, ay + t * dy), t


def _closest_route_distance(point, coordinates):
    best, along = float("inf"), 0.0
    traversed = 0.0
    for start, end in zip(coordinates, coordinates[1:]):
        distance, fraction = _point_segment_distance(point, start, end)
        segment = _distance_m(start, end)
        if distance < best:
            best, along = distance, traversed + fraction * segment
        traversed += segment
    return best, along


def _parse_stamp(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def route_report_assessment(route, reports_db, now=None):
    """Return a non-probabilistic condition-report burden; null means unknown."""
    coords = route.get("coordinates") or []
    empty = {
        "status": "limited", "score": None,
        "meaning": "No personal-safety prediction; this is a proxy from reviewed environmental reports only.",
        "verified_reports_used": 0, "nearby_unverified_reports": 0,
        "nearby_outdated_reports": 0,
        "infrastructure_condition": "Reports only; mapped pavement condition is unavailable.",
        "lighting": "Unavailable in the road graph and not inferred by a model.",
        "explanation": "No usable verified reports near this route. Missing reports do not mean the route is safe.",
        "formula": "100 * (1 - exp(-sum((severity/5)*exp(-age_days/90)*(1-distance_m/100)) / (2*max(route_km,0.5))))",
    }
    if len(coords) < 2 or not reports_db or not Path(reports_db).exists():
        return empty
    try:
        with closing(sqlite3.connect(reports_db)) as db:
            rows = db.execute("""SELECT latitude,longitude,severity,observed_at,created_at,
                verification_status,status FROM reports
                WHERE observation_kind='environmental' AND verification_status!='rejected'""").fetchall()
    except sqlite3.Error:
        return empty
    now = now or datetime.now(timezone.utc)
    burden, used, unverified, outdated = 0.0, 0, 0, 0
    for lat, lon, severity, observed, created, verification, status in rows:
        point = (float(lon), float(lat))
        distance, _ = _closest_route_distance(point, coords)
        if distance > REPORT_RADIUS_M:
            continue
        stamp = _parse_stamp(observed or created)
        age = (now - stamp).total_seconds() / 86400 if stamp else float("inf")
        if age < 0:
            age = 0
        if age > 180:
            outdated += 1
        if str(verification).lower() != "verified" or str(status).lower() in {"resolved", "rejected"}:
            if str(verification).lower() == "unverified":
                unverified += 1
            continue
        if age > 180:
            continue
        try:
            sev = max(1.0, min(5.0, float(severity)))
        except (TypeError, ValueError):
            continue
        burden += (sev / 5.0) * math.exp(-age / 90.0) * max(0.0, 1.0 - distance / REPORT_RADIUS_M)
        used += 1
    if not used:
        return {**empty, "nearby_unverified_reports": unverified,
                "nearby_outdated_reports": outdated}
    route_km = max(float(route.get("distance_m") or 0) / 1000.0, 0.5)
    score = round(100 * (1 - math.exp(-burden / (2 * route_km))))
    return {
        **empty, "status": "indicative", "score": score,
        "verified_reports_used": used, "nearby_unverified_reports": unverified,
        "nearby_outdated_reports": outdated,
        "explanation": f"Based on {used} current, verified environmental report(s) within 100 m of the route; unverified reports do not affect the score.",
    }


def route_facilities(route, roads_db, limit=20):
    """Return mapped facilities within 500 m of route geometry; hours stay unknown."""
    coords = route.get("coordinates") or []
    if len(coords) < 2 or not roads_db or not Path(roads_db).exists():
        return []
    min_lon, max_lon = min(p[0] for p in coords), max(p[0] for p in coords)
    min_lat, max_lat = min(p[1] for p in coords), max(p[1] for p in coords)
    midlat = math.radians((min_lat + max_lat) / 2)
    dlat = FACILITY_RADIUS_M / 110540
    dlon = FACILITY_RADIUS_M / (111320 * max(.2, math.cos(midlat)))
    try:
        with closing(sqlite3.connect(roads_db)) as db:
            rows = db.execute("""SELECT id,category,name,lat,lon FROM facilities
                WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?""",
                (min_lat-dlat, max_lat+dlat, min_lon-dlon, max_lon+dlon)).fetchall()
    except sqlite3.Error:
        return []
    found = []
    for ident, category, name, lat, lon in rows:
        distance, along = _closest_route_distance((float(lon), float(lat)), coords)
        if distance <= FACILITY_RADIUS_M:
            found.append({"id": ident, "category": category, "name": name or str(category),
                          "latitude": lat, "longitude": lon,
                          "distance_from_route_m": round(distance),
                          "along_route_m": round(along), "opening_status": "unknown",
                          "source": "local OpenStreetMap facility cache"})
    return sorted(found, key=lambda item: (item["distance_from_route_m"], item["along_route_m"]))[:limit]


def attach_route_indicators(routes, roads_db, reports_db):
    for route in routes:
        route["route_risk"] = route_report_assessment(route, reports_db)
        route["nearby_facilities"] = route_facilities(route, roads_db)
        route["community_ratings"] = {
            "status": "not_included", "meaning": "Location ratings are broad, unverified and not route-specific; they do not affect route scoring."}
    shortest = min((r.get("distance_m", 0) for r in routes), default=0)
    eligible = [r for r in routes if r.get("distance_m", 0) <= shortest * 1.25]
    comparable = bool(eligible) and all(r["route_risk"]["score"] is not None for r in eligible)
    chosen = min(eligible, key=lambda r: (r["route_risk"]["score"], r.get("distance_m", 0))) if comparable else (routes[0] if routes else None)
    for route in routes:
        route["recommended"] = route is chosen
    if chosen and comparable:
        chosen["recommendation_reason"] = "Lowest current verified environmental-report burden among evidence-covered routes within 25% of the shortest route; farther routes are excluded from recommendation ranking. This score is not a personal-safety probability."
        status = "evidence_limited_comparison"
    else:
        if chosen:
            chosen["recommendation_reason"] = "Shown first using the existing route preference. Available verified reports are insufficient to rank routes by reported conditions."
        status = "limited_data"
    return {"status": status, "recommended_route_index": routes.index(chosen) if chosen else None,
            "meaning": "Route condition indicators do not predict crime, harassment, or overall personal safety.",
            "detour_limit": 1.25}
