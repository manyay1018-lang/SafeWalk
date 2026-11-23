"""Stream the supplied GeoJSON into a compact local SQLite graph cache.

The source GeoJSON is read-only. Run from the project root with
`python -m geospatial.import_roads`.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SOURCE = Path("datasets/raw/bengaluru_roads.geojson")
DEST = Path("datasets/processed/roads.sqlite")


def features(path: Path, chunk_size: int = 1024 * 1024):
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as source:
        buffer = ""
        started = False
        eof = False
        while not eof:
            chunk = source.read(chunk_size)
            eof = not chunk
            buffer += chunk
            if not started:
                marker = buffer.find('"features"')
                if marker < 0:
                    if eof:
                        raise ValueError("GeoJSON has no features array")
                    buffer = buffer[-32:]
                    continue
                array_start = buffer.find("[", marker)
                if array_start < 0:
                    continue
                buffer = buffer[array_start + 1:]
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


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Missing source data: {SOURCE}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        raise SystemExit(f"Refusing to replace existing graph cache: {DEST}. Remove it manually if you intend to rebuild.")
    db = sqlite3.connect(DEST)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript("""
      CREATE TABLE nodes(id INTEGER PRIMARY KEY, lon REAL NOT NULL, lat REAL NOT NULL);
      CREATE TABLE edges(u INTEGER NOT NULL, v INTEGER NOT NULL, highway TEXT, length REAL NOT NULL,
        lon1 REAL NOT NULL, lat1 REAL NOT NULL, lon2 REAL NOT NULL, lat2 REAL NOT NULL);
      CREATE INDEX idx_edges_u ON edges(u); CREATE INDEX idx_edges_v ON edges(v);
      CREATE INDEX idx_nodes_lat_lon ON nodes(lat,lon);
    """)
    edge_batch, node_batch, count = [], {}, 0
    try:
        for feature in features(SOURCE):
            props = feature.get("properties") or {}
            geometry = feature.get("geometry") or {}
            coordinates = geometry.get("coordinates") or []
            if props.get("u") is None or props.get("v") is None or len(coordinates) < 2:
                continue
            first, last = coordinates[0], coordinates[-1]
            u, v = int(props["u"]), int(props["v"])
            node_batch[u] = (u, float(first[0]), float(first[1]))
            node_batch[v] = (v, float(last[0]), float(last[1]))
            length = float(props.get("length") or 0)
            if length <= 0:
                length = 1.0
            edge_batch.append((u,v,str(props.get("highway") or "unknown"),length,float(first[0]),float(first[1]),float(last[0]),float(last[1])))
            if len(edge_batch) >= 5000:
                db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)", edge_batch)
                db.executemany("INSERT OR IGNORE INTO nodes VALUES(?,?,?)", node_batch.values())
                db.commit(); count += len(edge_batch); edge_batch.clear(); node_batch.clear()
                print(f"Imported {count:,} road edges", flush=True)
        if edge_batch:
            db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)", edge_batch)
            db.executemany("INSERT OR IGNORE INTO nodes VALUES(?,?,?)", node_batch.values())
            db.commit(); count += len(edge_batch)
        print(f"Complete: {count:,} directed edges cached at {DEST}")
    except Exception:
        db.close()
        DEST.unlink(missing_ok=True)
        raise
    db.close()


if __name__ == "__main__":
    main()
