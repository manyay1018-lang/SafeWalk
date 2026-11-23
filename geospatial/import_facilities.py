"""Extract facility records from the preserved local Overpass cache, if present."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

GRAPH = Path("datasets/processed/roads.sqlite")


def elements(path: Path, chunk_size: int = 1024 * 1024):
    decoder=json.JSONDecoder(); buffer=""; started=False; eof=False
    with path.open("r",encoding="utf-8") as stream:
        while not eof:
            chunk=stream.read(chunk_size); eof=not chunk; buffer+=chunk
            if not started:
                marker=buffer.find('"elements"')
                if marker<0:
                    if eof: raise ValueError("Overpass JSON has no elements array")
                    buffer=buffer[-32:]; continue
                start=buffer.find("[",marker)
                if start<0: continue
                buffer=buffer[start+1:]; started=True
            while True:
                buffer=buffer.lstrip(" \r\n\t,")
                if buffer.startswith("]") or (eof and not buffer): return
                if not buffer: break
                try: item,end=decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if eof: raise
                    break
                if isinstance(item,dict): yield item
                buffer=buffer[end:]


def category(tags: dict) -> str | None:
    amenity=tags.get("amenity")
    if amenity in ("hospital","clinic"): return "hospital"
    if amenity in ("police",): return "police"
    if amenity in ("pharmacy",): return "pharmacy"
    if tags.get("highway")=="bus_stop" or tags.get("public_transport") in ("platform","stop_position","station"):
        return "public_transport"
    if tags.get("railway") in ("station","subway_entrance","tram_stop"): return "public_transport"
    return None


def main() -> None:
    if not GRAPH.exists(): raise SystemExit("Import the road graph first with `python -m geospatial.import_roads`.")
    candidates=[p for p in Path("cache").glob("*.json") if p.stat().st_size>1_000_000]
    if not candidates: raise SystemExit("No large local Overpass cache found; facility data remains unavailable offline.")
    source=max(candidates,key=lambda p:p.stat().st_size)
    with sqlite3.connect(GRAPH) as db:
        existing=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone()
        if existing and db.execute("SELECT COUNT(*) FROM facilities").fetchone()[0]:
            print("Facility cache already contains rows; leaving it unchanged.")
            return
        db.execute("CREATE TABLE IF NOT EXISTS facilities(id TEXT PRIMARY KEY, category TEXT NOT NULL, name TEXT NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL, osm_type TEXT NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_facilities_lat_lon ON facilities(lat,lon)")
        batch=[]; count=0
        for element in elements(source):
            tags=element.get("tags") or {}; kind=category(tags)
            if not kind: continue
            center=element.get("center") or element
            if center.get("lat") is None or center.get("lon") is None: continue
            osm_type=str(element.get("type","object")); osm_id=str(element.get("id",""))
            batch.append((f"{osm_type}/{osm_id}",kind,str(tags.get("name") or f"Unnamed {kind}"),float(center["lat"]),float(center["lon"]),osm_type))
            if len(batch)>=1000:
                db.executemany("INSERT OR REPLACE INTO facilities VALUES(?,?,?,?,?,?)",batch); count+=len(batch); batch.clear()
        if batch: db.executemany("INSERT OR REPLACE INTO facilities VALUES(?,?,?,?,?,?)",batch); count+=len(batch)
        db.commit()
    print(f"Imported {count:,} locally cached OSM facilities from {source}; source file was not modified.")


if __name__=="__main__": main()
