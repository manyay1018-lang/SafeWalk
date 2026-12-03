# SafeWalk AI

SafeWalk is an offline-first Bengaluru walking and community infrastructure demonstrator. It combines a locally cached OpenStreetMap graph with submitted environmental reports. It does not predict crime or guarantee a route is safe.

## Run locally

Use Python 3.12 or another version supported by the installed requirements:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    Copy-Item .env.example .env
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

Set the generated value as SAFEWALK_ENCRYPTION_KEY in the local .env file before starting, and back it up securely. Add your private owner email as SAFEWALK_ADMIN_EMAIL and a unique password of at least 12 characters as SAFEWALK_ADMIN_PASSWORD. The application provisions that account as the sole administrator at startup; public registration always creates a normal user. The encryption key is required for encrypted account contacts, private reports, private health records, SOS coordinates, and companion moderation notes. Losing the key makes those values unreadable. Do not commit .env or share the owner password.

Start the API from this project directory:

    python -m uvicorn backend.main:app --reload

Open http://127.0.0.1:8000. Interactive OpenAPI documentation is at /docs. Sign in to the automatically provisioned owner account with the configured email and password. Do not expose the development server publicly.

The default derived road/facility cache is datasets/processed/roads.sqlite. SAFEWALK_ROAD_DB can select another graph. SAFEWALK_DB selects the account/report SQLite database. The geospatial/import_facilities.py importer refreshes derived facility records from the preserved local source.

## Main features

- Location selection with current-device consent, saved manual coordinates, or a map/place selection. Nearby searches require an explicit point; no central-city fallback is used.
- Facility search by category and name against a partial local OSM cache. Missing addresses are reported as unavailable, not inferred.
- Directed walking routes with shortest, balanced, main-road, pedestrian-infrastructure and recent-report preferences. Results include distance, rough walking ETA, selected mapped road classes, alternatives where possible, and an explanation. Report data is incomplete and does not establish safety.
- Bus/metro place discovery and walking connections. Live routes, schedules, arrivals, fares and transit itineraries are not connected.
- Text reporting with category, time, selected location, duplicate warning, anonymous tracking, status tracking, confirmation and admin review. A report owner may optionally upload a JPG/PNG road photo under 10 MB for separate YOLO road detection and infrastructure classification; anonymous owners must provide their tracking token. The photo is discarded after inference and only the YOLO class summary is attached. Photos are optional and should never be taken during a threatening situation.
- Community Safety Feedback for signed-in users: choose a location by search/map/current/selected start, submit a 1–5 experience rating and optional lighting, footpath, crowd, visibility, transit and travel-context observations. Feedback is encrypted where textual and awaits owner moderation before public display; users can review, edit or delete their own submissions in My Feedback. The public Home feed and Travel/Nearby maps show only approved, coarsely mapped community opinions. Comments that contain identifying contact/address patterns are rejected, map points are rounded, and feedback never changes route-risk scores or verifies an incident.
- Local SOS queue, saved emergency contacts and a handoff to the device SMS dialer. The project server does not send or confirm emergency alerts.
- Private encrypted period, symptom and mood records, optional session-only in-app period and symptom check-in reminders, plus non-diagnostic health and crisis resource guidance.
- Opt-in companion travel interests matched by broad destination and departure window. Connection requests require acceptance; block/report and admin moderation are included. No live location is shared.
- Admin report verification, status management, report-density map and latest persisted Spark analytics.
- Kafka report consumer with validation, idempotent insertion and a dead-letter table for poison events.
- When disconnected, environmental reports can be queued with AES-GCM encryption in the current browser tab session and submitted after reconnection. Private safety reports, images and SOS coordinates are not queued. Keep the tab open until synchronization completes; offline does not contact responders.

## Trained road-damage model

The supplied checkpoint is backend/models/safewalk_best.pt, a trained Ultralytics YOLO11n detector using 640-pixel inference and four classes: Longitudinal, Transverse, Alligator and Pothole. The backend exposes POST /api/detect for YOLO compatibility and POST /api/analyze-image for the two separate model result objects. Signed-in users can optionally attach combined image analysis to a report through POST /api/reports/{report_id}/road-image. Detection output is a review aid, not an administrator verification.

The separate infrastructure classifier uses a multi-label MobileNetV2 head, so one image may report more than one visible condition. Its training pipeline and separate API result are implemented, but it has not been trained because the project has no reviewed, licensed seven-class dataset. See deep_learning/README.md and deep_learning/DATASETS.md. The supplied RDD2022 test split has 9,035 empty label files, so it cannot provide held-out metrics. No infrastructure-model accuracy or personal-safety prediction is claimed. Package pins and the current Windows TensorFlow import limitation are documented in the deep-learning guide.

## Kafka

Configure SAFEWALK_KAFKA_BROKER and SAFEWALK_KAFKA_TOPIC in .env. Reports are stored locally before best-effort publication; private safety reports are never sent to the shared topic. Start the consumer with:

    python -m backend.kafka_pipeline

Malformed events are saved as redacted dead-letter metadata before offsets are committed. Broker delivery is not guaranteed while the broker is unavailable; the local SQLite report remains.

## Spark batch

Install a compatible Java runtime and the optional Python dependency:

    python -m pip install -r big_data/requirements.txt
    python -m big_data.spark_batch

The batch job reads only non-rejected environmental reports, exports a CSV input under outputs/, and publishes category, daily, hourly and coarse spatial aggregates to analytics tables in the selected SAFEWALK_DB. Administrators can read the latest output from /api/admin/analytics. No crime or personal-safety classification is produced. PySpark has not been installed or executed in the current workspace; use a compatible Java/Spark environment to run the batch.

## Android

android_app/ contains a Java Gradle project scaffold with a WebView client, runtime geolocation permission handling and configurable backend URL. Follow android_app/README.md. This workspace has no Gradle, Java or Android SDK, so no APK build or device workflow has been verified.

## Tests

From the project root:

    python -m unittest discover -s tests -v
    python -m unittest discover -s deep_learning -v
    node --test tests/*.cjs

The Python suite uses isolated SQLite fixtures. JavaScript tests cover helper logic and parsing, not a full browser/device end-to-end run. The Windows session's Application Control policy blocks TensorFlow's native DLL, so TensorFlow import and infrastructure-model execution are not verified here. YOLO inference, a live Kafka broker, Spark execution, Android build/device workflows and production deployment require the external runtimes described above.

## Architecture

Browser and Android WebView clients call the FastAPI service. The service reads account/report SQLite data and the local OSM graph/facility cache, can run optional YOLO inference and a separate multi-label infrastructure classifier, publishes environmental reports to Kafka, and exposes administrator-only analytics persisted by the optional Spark batch job.

See PROJECT_COMPLETION_AUDIT.md for the phased implementation record, test outputs and known limitations.

## Latest feature enhancements

Travel and Nearby maps use backend tile configuration, resize after navigation, show selected origin/destination pins and render route geometry returned by the graph or configured route provider. Nearby facility markers and cards can be selected as destinations. Facilities and tiles still depend on incomplete OpenStreetMap data and network availability.

The encrypted journal includes a monthly calendar and stores a selected entry date inside the encrypted payload. Kindness Corner is optional and opt-in; requests expire after seven days, can be withdrawn, and enable private messages only after the owner accepts an offer. Report/block and owner moderation controls are provided. These are peer support tools, not emergency monitoring or professional care.

Broader walking coverage falls back to the OpenStreetMap-based Valhalla pedestrian demo after the user explicitly confirms that the selected start and destination coordinates may be sent externally. A managed OSRM-compatible or Valhalla endpoint can override it with `SAFEWALK_ROUTING_URL`; set `SAFEWALK_ROUTING_PROVIDER=valhalla` for a custom Valhalla URL and use `SAFEWALK_ROUTING_API_KEY` only when that endpoint requires it. The public demo is fair-use, best-effort development coverage; production deployments should use a managed/self-hosted router and their own client identifier. See `MAP_AND_ROUTING_REPAIR_REPORT.md`, `WELLNESS_CALENDAR_IMPLEMENTATION_REPORT.md`, and `KINDNESS_CORNER_IMPLEMENTATION_REPORT.md` for actual scope and test evidence.
