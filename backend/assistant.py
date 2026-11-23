"""Privacy-minimal intent and slot parsing for the local SafeWalk assistant.

This is a deterministic rules engine, not an LLM. It stores only conversation
slots (need names and optional coordinates), never raw user messages.
"""
from __future__ import annotations

import re

_INTENTS = {
    "pharmacy": ("sanitary napkin", "sanitary pad", "period product", "medicine", "pharmacy", "drugstore", "pads"),
    "toilet": ("restroom", "washroom", "public toilet", "toilet", "bathroom"),
    "hospital": ("hospital", "clinic", "doctor", "medical help"),
    "police": ("police station", "police"),
    "cafe": ("cafe", "coffee", "restaurant", "somewhere to wait", "place to wait", "comfortable to wait", "waiting place", "somewhere comfortable"),
    "public_transport": ("bus stop", "bus station", "metro", "train station", "transit"),
}
_COORDINATE = re.compile(r"(?<![\w.])(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)(?![\w.])")


def classify_message(message: str) -> dict:
    text = message.casefold()
    needs = [name for name, terms in _INTENTS.items() if any(term in text for term in terms)]
    route = any(term in text for term in ("route", "travel", "go to", "directions", "take me", "along the way"))
    transit = any(term in text for term in ("metro", "bus", "transit", "train"))
    unsupported_lighting = any(term in text for term in ("well lit", "well-lit", "lighting", "streetlight", "street light"))
    preference = "shortest" if "shortest" in text else "main_roads" if "main road" in text else "reported_conditions" if "reports" in text or "road condition" in text else "balanced"
    points = [(float(match.group(1)), float(match.group(2))) for match in _COORDINATE.finditer(message)]
    return {"needs": needs, "route_requested": route, "transit_requested": transit,
            "lighting_requested": unsupported_lighting, "preference": preference,
            "coordinates": points[:2]}


def validate_point(point) -> bool:
    return bool(point and len(point) == 2 and -90 <= float(point[0]) <= 90 and -180 <= float(point[1]) <= 180)
