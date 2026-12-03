
"""Condition-aware route search over the locally imported Bengaluru graph."""
from __future__ import annotations

import heapq
import math
import sqlite3
from datetime import datetime, timezone
from contextlib import closing
from pathlib import Path

_CACHE = {}
_ROAD_FACTOR = {
    "footway": 0.92,
    "pedestrian": 0.92,
    "path": 0.95,
    "residential": 1.0,
    "living_street": 0.96,
    "service": 1.04,
    "tertiary": 1.12,
    "secondary": 1.22,
    "primary": 1.45,
    "trunk": 1.8,
    "motorway": 2.2,
}


def _edge_cost(length, kind, preference, coords, observations):
    """Apply only preferences supported by the local road and report data."""
    if preference == "shortest":
        factor = 1.0
    elif preference == "main_roads":
        factor = {
            "primary": .72,
            "secondary": .82,
            "tertiary": .94,
            "residential": 1.0,
            "living_street": 1.08,
            "service": 1.18,
            "footway": 1.30,
            "pedestrian": 1.30,
            "path": 1.30,
        }.get(kind, 1.0)
    else:
        factor = _ROAD_FACTOR.get(kind, 1.08)
        if preference == "condition":
            factor *= .95 if kind in ("footway", "pedestrian", "path") else 1.08

    penalty = (
        _observation_cost(coords, length, observations)
        if preference == "reported_conditions"
        else 0.0
    )

    return length * factor + penalty


def _graph(path: Path):
    stat = path.stat()
    key = f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"

    if key in _CACHE:
        return _CACHE[key]

    with closing(sqlite3.connect(path)) as db:
        nodes = {
            int(i): (float(lon), float(lat))
            for i, lon, lat in db.execute(
                "SELECT id, lon, lat FROM nodes"
            )
        }

        edges = list(
            db.execute(
                """
                SELECT u, v, highway, length, lon1, lat1, lon2, lat2
                FROM edges
                """
            )
        )

    adj = {}

    for u, v, kind, length, lon1, lat1, lon2, lat2 in edges:
        u = int(u)
        v = int(v)

        edge = (
            v,
            max(1.0, float(length)),
            str(kind),
            (
                float(lon1),
                float(lat1),
                float(lon2),
                float(lat2),
            ),
        )

        adj.setdefault(u, []).append(edge)

        # Preserve the directed edges supplied by the OSMnx export.

    _CACHE[key] = (nodes, adj)

    return nodes, adj


def _distance(a, b):
    return (
        (a[0] - b[0])
        * 111320
        * math.cos(math.radians((a[1] + b[1]) / 2))
    ) ** 2 + (
        (a[1] - b[1]) * 110540
    ) ** 2


def _largest_component(adj):
    """Find the largest weakly connected component of the road graph."""

    cache_key = f"_main_component:{id(adj)}"

    if cache_key in _CACHE:
        return _CACHE[cache_key]

    undirected = {}

    for u, neighbors in adj.items():
        undirected.setdefault(u, set())

        for v, *_ in neighbors:
            undirected.setdefault(v, set())
            undirected[u].add(v)
            undirected[v].add(u)

    visited = set()
    largest = set()

    for node in undirected:
        if node in visited:
            continue

        component = set()
        stack = [node]
        visited.add(node)

        while stack:
            current = stack.pop()
            component.add(current)

            for neighbor in undirected[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        if len(component) > len(largest):
            largest = component

    _CACHE[cache_key] = largest

    return largest


def _nearest(nodes, point, adj):
    """Select the nearest road node in the largest connected component."""

    component = _largest_component(adj)
    candidates = component.intersection(nodes)

    if not candidates:
        raise ValueError("No connected road network found")

    nearest = min(
        candidates,
        key=lambda node: _distance(nodes[node], point)
    )
    if _distance(nodes[nearest], point) > 2000 ** 2:
        raise ValueError(
            "Selected point is outside the cached pedestrian graph coverage. "
            "This local graph covers Bengaluru; choose a mapped point within 2 km of it."
        )
    return nearest


def _report_index(reports_db):
    index = {}

    if not reports_db or not Path(reports_db).exists():
        return index

    with closing(sqlite3.connect(reports_db)) as db:
        try:
            rows = db.execute(
                """
                SELECT
                    r.latitude,
                    r.longitude,
                    r.severity,
                    r.observed_at,
                    r.created_at,
                    r.verification_status,
                    (
                        SELECT MAX(
                            0,
                            SUM(
                                CASE
                                    WHEN c.confirmation='present' THEN 1
                                    ELSE -1
                                END
                            )
                        )
                        FROM report_confirmations c
                        WHERE c.report_id=r.id
                    ) confirmations
                FROM reports r
                WHERE r.observation_kind='environmental'
                AND r.verification_status!='rejected'
                """
            ).fetchall()

        except sqlite3.OperationalError:
            return index

    now = datetime.now(timezone.utc)

    for (
        lat,
        lon,
        severity,
        observed_at,
        created_at,
        verification_status,
        confirmations,
    ) in rows:

        try:
            stamp = datetime.fromisoformat(
                str(observed_at or created_at).replace("Z", "+00:00")
            )

            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)

            age_days = max(
                0,
                (
                    now - stamp.astimezone(timezone.utc)
                ).total_seconds() / 86400,
            )

            if age_days > 180:
                continue

            verified_factor = (
                1.4 if verification_status == "verified" else 1.0
            )

            adjusted = min(
                5.0,
                max(1.0, min(5.0, float(severity)))
                * math.exp(-age_days / 90)
                * (1 + 0.2 * min(3, int(confirmations or 0)))
                * verified_factor,
            )

        except (TypeError, ValueError):
            adjusted = max(
                1.0,
                min(5.0, float(severity))
            ) * .35

        index.setdefault(
            (math.floor(lat / .002), math.floor(lon / .002)),
            [],
        ).append((lat, lon, adjusted))

    return index


def _observation_cost(coords, length, observations):
    if not observations:
        return 0.0

    lon = (coords[0] + coords[2]) / 2
    lat = (coords[1] + coords[3]) / 2

    cell_lat = math.floor(lat / .002)
    cell_lon = math.floor(lon / .002)

    penalty = 0.0

    for y in range(cell_lat - 1, cell_lat + 2):
        for x in range(cell_lon - 1, cell_lon + 2):

            for rlat, rlon, severity in observations.get((y, x), ()):
                distance = math.sqrt(
                    _distance((lon, lat), (rlon, rlat))
                )

                if distance < 100:
                    penalty = max(
                        penalty,
                        length * (severity / 5) * .35
                        * (1 - distance / 100),
                    )

    return penalty


def _dijkstra(
    nodes,
    adj,
    source,
    target,
    preference,
    observations=None,
    blocked=None,
):
    queue = [(0.0, source)]
    dist = {source: 0.0}
    parent = {}

    while queue:
        cost, node = heapq.heappop(queue)

        if cost != dist.get(node):
            continue

        if node == target:
            break

        for nxt, length, kind, coords in adj.get(node, ()):

            if blocked == (node, nxt):
                continue

            candidate = cost + _edge_cost(
                length,
                kind,
                preference,
                coords,
                observations,
            )

            if candidate < dist.get(nxt, float("inf")):
                dist[nxt] = candidate
                parent[nxt] = (node, length, coords, kind)

                heapq.heappush(
                    queue,
                    (candidate, nxt),
                )

    if target not in dist:
        return None

    path = []
    cursor = target

    while cursor != source:
        prev, length, coords, kind = parent[cursor]

        path.append(
            (prev, cursor, length, coords, kind)
        )

        cursor = prev

    path.reverse()

    return path, dist[target]


def calculate_routes(
    db_path,
    start,
    end,
    preference="balanced",
    reports_db=None,
):
    if preference not in {
        "balanced",
        "shortest",
        "main_roads",
        "condition",
        "reported_conditions",
    }:
        raise ValueError(
            "Choose balanced, shortest, main_roads, condition, "
            "or reported_conditions"
        )

    nodes, adj = _graph(Path(db_path))

    if not nodes:
        raise ValueError("Road graph is empty")

    # Snap both endpoints to the largest connected road component.
    source = _nearest(
        nodes,
        (start[1], start[0]),
        adj,
    )

    target = _nearest(
        nodes,
        (end[1], end[0]),
        adj,
    )

    if source == target:
        raise ValueError(
            "Start and destination snap to the same road point"
        )

    observations = _report_index(reports_db)

    primary_result = _dijkstra(
        nodes, adj, source, target, preference, observations
    )
    if not primary_result:
        raise ValueError(
            "No connected pedestrian route found between those points"
        )

    path, cost = primary_result

    geometry = (
        [[path[0][3][0], path[0][3][1]]]
        + [
            [edge[3][2], edge[3][3]]
            for edge in path
        ]
    )

    alternatives = []

    # Generate distinct directed alternatives by excluding individual primary
    # edges, then rank them by the same preference and report costs.
    ranked = sorted(
        path,
        key=lambda e: _edge_cost(e[2], e[4], preference, e[3], observations),
        reverse=True,
    )[:12]

    alternative_candidates = {}

    for u, v, _, _, _ in ranked:
        candidate = _dijkstra(
            nodes,
            adj,
            source,
            target,
            preference,
            observations,
            (u, v),
        )

        if candidate and candidate[0] != path:
            altpath, altcost = candidate
            signature = tuple((edge[0], edge[1]) for edge in altpath)
            if signature in alternative_candidates:
                continue
            alternative_candidates[signature] = (altpath, altcost)

    for altpath, altcost in sorted(
        alternative_candidates.values(), key=lambda item: item[1]
    )[:2]:
        altcoords = (
            [[altpath[0][3][0], altpath[0][3][1]]]
            + [[e[3][2], e[3][3]] for e in altpath]
        )
        alternatives.append({
            "coordinates": altcoords,
            "distance_m": round(sum(e[2] for e in altpath), 1),
            "weighted_cost": round(altcost, 1),
            "assessment": (
                "Mapped infrastructure weighting only; "
                "not a personal-safety prediction."
            ),
        })


    report_db = (
        Path(reports_db)
        if reports_db
        else Path("datasets/processed/safewalk.db")
    )

    report_count = 0

    if report_db.exists():
        with closing(sqlite3.connect(report_db)) as db:
            try:
                report_count = db.execute(
                    """
                    SELECT COUNT(*)
                    FROM reports
                    WHERE observation_kind='environmental'
                    AND verification_status!='rejected'
                    """
                ).fetchone()[0]

            except sqlite3.OperationalError:
                report_count = 0

    distance = round(
        sum(edge[2] for edge in path),
        1,
    )

    road_classes = {}
    for u, v, length, coords, kind in path:
        road_classes[kind] = road_classes.get(kind, 0.0) + length

    primary = {
        "coordinates": geometry,
        "distance_m": distance,
        "estimated_minutes": round(distance / 80),
        "weighted_cost": round(cost, 1),
        "preference": preference,
        "reason": {
            "shortest": "Minimizes mapped walking distance.",
            "main_roads": (
                "Favors mapped larger road classes; "
                "lighting and pedestrian quality are not measured."
            ),
            "condition": (
                "Favors mapped footways and pedestrian paths."
            ),
            "reported_conditions": (
                "Avoids nearby submitted environmental observations "
                "where available."
            ),
            "balanced": (
                "Balances road class and walking access."
            ),
        }.get(
            preference,
            "Balances road class and walking access.",
        ),
        "assessment": (
            "Environmental observations are incomplete. "
            "This route is not labeled safe."
        ),
        "environmental_reports_considered": report_count,
        "mapped_road_class_distance_m": {
            kind: round(metres, 1) for kind, metres in sorted(road_classes.items())
        },
        "mapped_road_class_coverage": round(
            sum(metres for kind,metres in road_classes.items() if kind!="unknown") / distance, 3
        ) if distance else 0,
    }

    alternatives = [
        {
            **item,
            "estimated_minutes": round(item["distance_m"] / 80),
            "preference": "avoid_primary_segment",
            "reason": (
                "Alternative generated by excluding a segment "
                "from the primary route."
            ),
        }
        for item in alternatives
    ]

    from geospatial.route_recommendation import attach_route_indicators
    routes = [primary, *alternatives]
    recommendation = attach_route_indicators(routes, db_path, reports_db)

    return {
        "route": primary,
        "alternatives": alternatives,
        "routes": routes,
        "recommendation": recommendation,
        "algorithm": "Dijkstra",
        "graph_nodes": len(nodes),
        "graph_edges": sum(map(len, adj.values())),
        "networkx_available": False,
        "routing_engine": "stdlib directed Dijkstra",
        "offline_data": True,
        "preference": preference,
    }
