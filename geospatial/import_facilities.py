
"""Import and update facilities from the preserved local Overpass cache."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

GRAPH = Path("datasets/processed/roads.sqlite")


def elements(path: Path, chunk_size: int = 1024 * 1024):
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    eof = False

    with path.open("r", encoding="utf-8") as stream:
        while not eof:
            chunk = stream.read(chunk_size)
            eof = not chunk
            buffer += chunk

            if not started:
                marker = buffer.find('"elements"')
                if marker < 0:
                    if eof:
                        raise ValueError("Overpass JSON has no elements array")
                    buffer = buffer[-32:]
                    continue
                start = buffer.find("[", marker)
                if start < 0:
                    continue
                buffer = buffer[start + 1:]
                started = True

            while True:
                buffer = buffer.lstrip(" \r\n\t,")
                if buffer.startswith("]") or (eof and not buffer):
                    return
                if not buffer:
                    break
                try:
                    item, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if eof:
                        raise
                    break
                if isinstance(item, dict):
                    yield item
                buffer = buffer[end:]


def category(tags: dict) -> str | None:
    amenity = tags.get("amenity")

    if amenity == "hospital":
        return "hospital"
    if amenity == "clinic":
        return "clinic"
    if amenity == "doctors":
        return "doctors"
    if amenity == "police":
        return "police"
    if amenity == "pharmacy":
        return "pharmacy"
    if tags.get("shop") == "chemist":
        return "pharmacy"
    if amenity == "toilets":
        return "public_toilet"
    if amenity == "restaurant":
        return "restaurant"
    if amenity == "cafe":
        return "cafe"
    if amenity == "bench":
        return "waiting_place"

    # Identify metro before generic railway/public transport.
    if tags.get("subway") == "yes":
        return "metro"
    if tags.get("railway") == "subway_entrance":
        return "metro"

    if tags.get("highway") == "bus_stop" or amenity == "bus_station":
        return "bus"

    if tags.get("railway") == "station":
        return "rail_station"

    if tags.get("public_transport") in ("platform", "stop_position", "station"):
        return "public_transport"

    return None


def address_from_tags(tags: dict) -> str:
    if tags.get("addr:full"):
        return str(tags["addr:full"])

    parts = []

    house = tags.get("addr:housenumber")
    street = tags.get("addr:street")

    if house:
        parts.append(str(house))
    if street:
        parts.append(str(street))

    for key in ("addr:suburb", "addr:neighbourhood", "addr:city",
                "addr:postcode", "addr:state"):
        value = tags.get(key)
        if value and str(value) not in parts:
            parts.append(str(value))

    return ", ".join(parts)


def main() -> None:
    if not GRAPH.exists():
        raise SystemExit("Import the road graph first.")

    candidates = [
        p for p in Path("cache").glob("*.json")
        if p.stat().st_size > 1_000_000
    ]
    if not candidates:
        raise SystemExit("No large local Overpass cache found.")

    source = max(candidates, key=lambda p: p.stat().st_size)

    with sqlite3.connect(GRAPH) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS facilities (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                osm_type TEXT NOT NULL,
                address TEXT NOT NULL DEFAULT '',
                transport_type TEXT NOT NULL DEFAULT ''
            )
        """)

        columns = {
            row[1] for row in db.execute("PRAGMA table_info(facilities)")
        }

        if "address" not in columns:
            db.execute(
                "ALTER TABLE facilities ADD COLUMN address TEXT NOT NULL DEFAULT ''"
            )
        if "transport_type" not in columns:
            db.execute(
                "ALTER TABLE facilities ADD COLUMN transport_type TEXT NOT NULL DEFAULT ''"
            )

        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_facilities_lat_lon "
            "ON facilities(lat, lon)"
        )

        batch = []
        count = 0

        for element in elements(source):
            tags = element.get("tags") or {}
            kind = category(tags)

            if not kind:
                continue

            center = element.get("center") or element
            if center.get("lat") is None or center.get("lon") is None:
                continue

            osm_type = str(element.get("type", "object"))
            osm_id = str(element.get("id", ""))

            transport_type = (
                kind if kind in ("metro", "bus", "rail_station") else ""
            )

            batch.append((
                f"{osm_type}/{osm_id}",
                kind,
                str(tags.get("name") or f"Unnamed {kind}"),
                float(center["lat"]),
                float(center["lon"]),
                osm_type,
                address_from_tags(tags),
                transport_type,
            ))

            if len(batch) >= 1000:
                db.executemany("""
                    INSERT INTO facilities
                    (id, category, name, lat, lon, osm_type, address, transport_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        category = excluded.category,
                        name = excluded.name,
                        lat = excluded.lat,
                        lon = excluded.lon,
                        osm_type = excluded.osm_type,
                        address = excluded.address,
                        transport_type = excluded.transport_type
                """, batch)
                count += len(batch)
                batch.clear()

        if batch:
            db.executemany("""
                INSERT INTO facilities
                (id, category, name, lat, lon, osm_type, address, transport_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    category = excluded.category,
                    name = excluded.name,
                    lat = excluded.lat,
                    lon = excluded.lon,
                    osm_type = excluded.osm_type,
                    address = excluded.address,
                    transport_type = excluded.transport_type
            """, batch)
            count += len(batch)

        db.commit()

    print(f"Updated {count:,} facility records from {source}.")
    print("Existing facility records not found in the source were preserved.")


if __name__ == "__main__":
    main()

