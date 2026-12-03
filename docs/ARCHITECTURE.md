# SafeWalk architecture and data flow

The browser and Java WebView client call one same-origin FastAPI service.

```mermaid
flowchart LR
  Web[Web client] --> API[FastAPI]
  Android[Android Java WebView] --> API
  API --> DB[(SQLite accounts, reports, encrypted private records)]
  API --> OSM[(Local OSM graph and facility cache)]
  API --> YOLO[Optional YOLO11n image inference]
  API --> Kafka[Best-effort environmental report producer]
  Kafka --> Topic[(safewalk-reports)]
  Topic --> Consumer[Validated idempotent consumer]
  Consumer --> DB
  DB --> Spark[Optional PySpark batch]
  Spark --> Analytics[(Admin-only aggregate tables)]
```

## Data boundaries

- Environmental reports are public community submissions. They stay unverified until an administrator reviews them. Only this report class is eligible for Kafka publication and Spark aggregation.
- Private safety-report descriptions and coordinates are encrypted in SQLite and owner-scoped. They are excluded from shared-stream and analytics processing.
- Emergency contacts, precise SOS coordinates, private health records, and companion moderation notes are encrypted using SAFEWALK_ENCRYPTION_KEY.
- Companion travel interests match a broad destination area and departure window. The interface does not publish live location, contact information, or continuous tracking.
- Road-image uploads are decoded in memory, passed to the model, then discarded. The report stores the model class summary; the administrator remains responsible for review.
- Missing reports and missing OSM facilities are unknowns, not evidence of safety or absence.

## External systems

OpenStreetMap tiles, Photon search, Kafka, PySpark/Java, PyTorch/Ultralytics, Android SDK, and any emergency contact handoff are external dependencies. Local HTTP endpoints and tests do not demonstrate their live availability or successful delivery.
