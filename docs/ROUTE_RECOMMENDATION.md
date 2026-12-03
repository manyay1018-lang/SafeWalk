# Route comparison and evidence limits

SafeWalk route comparison is an informational walking aid. It does **not** predict crime, harassment, personal safety, or whether a place is safe. Images and model outputs are not used in route scoring.

The checked-in local graph covers Bengaluru only. When a selected point falls outside it, SafeWalk asks before sending the two selected endpoints to the OpenStreetMap-based Valhalla pedestrian demo. A returned external route uses the provider's real pedestrian geometry/metrics, is labeled external, and has no SafeWalk report-risk score. This public endpoint is fair-use and best-effort; deployments should configure their own managed routing service.

## Data used

- **Road geometry and route alternatives:** local directed road graph in `datasets/processed/roads.sqlite`, prepared by `geospatial.import_roads` from the Bengaluru road GeoJSON source. Dijkstra and the existing route preferences remain in `geospatial/routing.py`.
- **Environmental condition reports:** the SafeWalk reports database. Only environmental reports with `verification_status='verified'`, status other than resolved/rejected, a usable timestamp, and age at most 180 days may contribute to the displayed condition indicator. Crime/harassment records are excluded.
- **Facilities:** `facilities` rows from the same local OpenStreetMap cache, selected within 500 m of route geometry. They are mapped entries, may be incomplete or stale, and have no reliable opening-hours field. The UI therefore says opening status is unknown.
- **Community ratings:** ratings are broad location ratings and are not route-specific or independently verified. They are explicitly excluded from scoring and route ranking.
- **Lighting and measured road condition:** the graph has no lighting-condition field or measured road-surface condition. Lighting is shown as unavailable. Current SafeWalk infrastructure classifiers are not used.

## Condition report indicator

For each route, let `d` be distance from a verified report to the closest route segment in metres and `a` be report age in days. Reports farther than 100 m, older than 180 days, unresolved status excluded, unverified, rejected, or without a valid timestamp do not contribute.

```text
burden = sum((clamp(severity, 1, 5) / 5)
             * exp(-age_days / 90)
             * (1 - distance_m / 100))
indicator = round(100 * (1 - exp(-burden / (2 * max(route_km, 0.5))))
```

This 0–100 number is a transparent **reported-condition burden proxy**, not a calibrated probability or validated safety score. A missing score means insufficient verified evidence, not zero risk. Nearby unverified and outdated report counts are shown separately and never treated as negative evidence. Conflicting unverified reports do not change the indicator.

## Route recommendation

The existing route alternatives are retained. When every route at or below 125% of the shortest route has a numeric indicator, SafeWalk suggests the route with the lowest indicator; routes beyond the 25% detour cap are excluded from this ranking. When evidence is missing for any eligible route, SafeWalk keeps the first route produced by the existing preference and says condition evidence is insufficient for ranking. Distance and estimated duration remain visible for each returned option. Duration is a rough 80 m/min walking estimate, not a live travel time.

The graph's road-class preference describes mapped road classes only. It is not treated as measured sidewalk quality, lighting, surveillance, crime exposure, or accessibility. The `reported_conditions` preference can still affect the existing path search based on submitted observations; the new recommendation layer separately requires reviewed evidence.

## Facilities and map

The Leaflet route map displays all returned local or consented external walking routes and markers for cached facilities near the suggested route. Cards list nearby route facilities and their distance from the route. Hospital, clinic, pharmacy, police and transport entries can be missing from the cache; their presence does not mean open, staffed, or reachable. Bus, Metro, and Mixed modes continue to return explicitly labelled walking connections and nearby mapped stops when available. No live transit itinerary, arrival, service, fare, or transfer is fabricated.

## Privacy and API compatibility

`GET /api/route` keeps its existing route fields and walking response. Additive fields are `recommendation`, per-route `route_risk`, `nearby_facilities`, `community_ratings`, and `recommended`. Transit modes retain `transit_available: false`, `walking_options`, and their existing limitations, with an additive walking recommendation. No new user location persistence or authentication behavior was added.

## Validation

Route tests use temporary synthetic SQLite fixtures only. They cover absent reports, unverified and stale reports, recency decay, route comparisons and the detour cap, facility opening-status uncertainty, route API fields, and the existing transit response shape. They do not represent production report counts or model performance. See the development change summary for the executed test command and result.
