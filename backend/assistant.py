"""Privacy-minimal intent parsing for the local SafeWalk rules assistant.

The session stores current intent slots, selected coordinates, and returned
public facility records for follow-ups; it never stores raw user messages.
"""
from __future__ import annotations

import re

_INTENTS = {
    "pharmacy": ("sanitary napkin", "sanitary pad", "sanitary product", "period product", "medicine", "medical store", "chemist", "pharmacy", "pharmacies", "drugstore", "pads"),
    "toilet": ("public restroom", "restroom", "washroom", "washrooms", "public toilet", "toilet", "toilets", "bathroom", "bathrooms"),
    "hospital": ("hospital", "clinic", "doctor", "medical help"),
    "police": ("police station", "police"),
    "cafe": ("cafe", "coffee", "restaurant", "somewhere to wait", "place to wait", "comfortable to wait", "waiting place", "somewhere comfortable"),
    "public_transport": ("bus stop", "bus station", "metro", "train station", "transit"),
    "waiting_place": ("waiting place", "place to wait", "somewhere to wait", "bench", "rest while waiting"),
}
_COORDINATE = re.compile(r"(?<![\w.])(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)(?![\w.])")


def classify_message(message: str) -> dict:
    text = message.casefold()
    needs = [name for name, terms in _INTENTS.items() if any(term in text for term in terms)]
    # Avoid matching "police" as an arbitrary substring and recognize common inflections.
    if re.search(r"\bpolice\b", text) and "police" not in needs:
        needs.append("police")
    route = bool(re.search(r"\b(routes?|directions?|navigate|navigation)\b", text)) or any(
        term in text for term in ("go to", "take me", "along the way", "get to", "travel to", "travelling to", "traveling to", "use this destination"))
    transit = any(term in text for term in ("metro", "bus", "transit", "train"))
    requested_modes = [mode for mode, terms in {
        "metro": ("metro",), "bus": ("bus",), "mixed": ("bus and metro", "metro and bus", "bus/metro", "mixed transit")
    }.items() if any(term in text for term in terms)]
    unsupported_lighting = any(term in text for term in ("well lit", "well-lit", "lighting", "streetlight", "street light"))
    preference = "shortest" if "shortest" in text else "main_roads" if "main road" in text else "reported_conditions" if "reports" in text or "road condition" in text else "balanced"
    points = [(float(match.group(1)), float(match.group(2))) for match in _COORDINATE.finditer(message)]
    map_requested = any(term in text for term in ("show them on the map", "show on the map", "display them", "map these", "show these on map"))
    explicit_only = bool(re.search(r"\bonly\b", text))
    nearest = any(term in text for term in ("nearest", "closest"))
    return {"needs": needs, "route_requested": route, "transit_requested": transit,
            "lighting_requested": unsupported_lighting, "preference": preference,
            "transit_mode": requested_modes[0] if requested_modes else "mixed" if transit else None,
            "coordinates": points[:2], "map_requested": map_requested,
            "explicit_only": explicit_only, "nearest": nearest}


def validate_point(point) -> bool:
    return bool(point and len(point) == 2 and -90 <= float(point[0]) <= 90 and -180 <= float(point[1]) <= 180)
