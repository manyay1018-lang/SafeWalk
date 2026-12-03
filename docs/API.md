# API guide

The running FastAPI app provides interactive request schemas and response examples at /docs. Authentication uses an HttpOnly SameSite cookie in the browser; protected endpoints can also accept a bearer token for clients.

## Location and travel

- GET /api/places/search and GET /api/places/reverse
- GET /api/facilities requires latitude/longitude and accepts category and text query
- GET /api/route accepts endpoints and preference; routes are calculated on the local graph when covered. For graph misses, `external_routing_consent=true` explicitly permits sending the selected endpoints to the external pedestrian router. Without consent the API returns HTTP 409 with a confirmation prompt.
- GET /api/route with mode bus/metro/mixed returns mapped transit places and walking-only connections, with live transit unavailable explicitly
- POST /api/assistant/chat accepts a message, selected coordinates, location source/consent and route preference

## Reports and operations

- POST /api/reports creates a report. Sign-in is required unless anonymous is explicitly selected; anonymous responses return a private tracking token once.
- POST /api/reports/{report_id}/road-image accepts an optional JPG/PNG for a report owned by the signed-in user. Limit: 10 MiB.
- POST /api/detect accepts a JPG/PNG for detection without creating a report.
- POST /api/analyze-image accepts a JPG/PNG and returns separate `road_damage` (YOLO object detections) and `infrastructure` (multi-label classifier) objects. Until a trained classifier is installed, infrastructure status is `not_trained`; YOLO remains available. Low-confidence classifier output abstains instead of asserting a condition.
- GET /api/reports/{report_id} reports status to an owner or a valid anonymous tracking token.
- POST /api/reports/{report_id}/confirm records an independent environmental confirmation.
- Admin endpoints under /api/admin require an administrator role; they cover report review, status, summaries, heatmaps, and processed analytics.

## Account privacy, SOS and companion travel

- Account, preferences, emergency contacts, private records and SOS endpoints require authentication.
- SOS precise coordinates require the server-validated share_location_consent flag.
- Companion profile opt-in, travel interests, matching, connection requests, block/report, and admin moderation use /api/companion and admin-only companion moderation routes. Accepted requests do not trigger tracking or reveal live coordinates.
- POST /api/health/support returns bounded non-diagnostic information and official resource links.

## Delivery boundary

The application does not deliver remote SOS alerts, SMS, police notifications, live transit itineraries, or push notifications. A local queued SOS is not a sent or confirmed alert.

Image models identify visible conditions only. Their outputs do not determine whether a location is safe, predict crime/harassment, or replace report verification.
