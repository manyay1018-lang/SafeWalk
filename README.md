# SafeWalk AI

Offline-first Bengaluru pedestrian mobility and infrastructure observation demonstrator. It combines the supplied OpenStreetMap pedestrian network with community-submitted, time-stamped environmental observations. **It does not predict crime or certify a route as safe.** The supplied sample has no validated crime or infrastructure condition labels.

## What is implemented

- FastAPI registration/login by username or email; registration validates full name, username, email, E.164 phone, password and confirmation. Profiles include language, travel modes, accessibility, route and location preferences.
- Mobile-first browser client with guest use, a local conversational planner, home dashboard, place-name travel search, manual/on-demand location, reports, ratings, nearby mapped-place search and walking routes. The normal travel interface does not display or ask users to enter coordinates.
- Deterministic assistant intent/follow-up flow that can combine a facility need with the existing route engine. It stores only short-lived intent slots and explicit coordinates; raw messages are not stored and no generative model is used.
- Walking route options for shortest distance, larger mapped road classes, pedestrian paths, and nearby recent environmental reports. Results include an alternate when one can be found, a rough walking-time estimate, and reasons. There is no lighting or observed-footfall dataset.
- Text complaints support manual/on-demand GPS, incident timestamps, anonymous submission with a private tracking token, duplicate warnings, owner-only private safety reports, independent environmental confirmations and admin review/verification status. Photos and voice are not supported and are not required.
- Local SOS event with an 8-second cancel countdown and a `tel:112` action. A user may open a saved contact's SMS composer after consent; SafeWalk cannot see whether a message was sent or delivered, and the server does not contact emergency services.
- Additive SQLite migrations preserve accounts and reports. Names, emails, phone numbers, private report text/locations, SOS locations, contacts, and health/journal payloads use Fernet encryption; database session tokens are SHA-256 digests and browser sessions use HttpOnly SameSite cookies. Admin APIs enforce roles; an operator explicitly bootstraps an account through `SAFEWALK_ADMIN_USERNAME`.
- Admin report review, verification labels, status changes, time/category summaries, confirmation counts and complaint-density visualization. These describe submissions, not verified incidents or crime rates.
- Device-side report/SOS retry queue if the already-open browser app loses connectivity; server-side graph and facility cache.
- Existing Kafka producer/consumer, Spark batch aggregation, descriptive condition scoring, spatial DBSCAN/anomaly review, and TensorFlow training/inference scripts.
- Java Android WebView source shell. No Gradle project or APK is present.

Period, symptom and wellbeing records are saved per account as encrypted private journal entries. A stable `SAFEWALK_ENCRYPTION_KEY` is required for these writes and for registration with contact details. Keep a backed-up copy outside the database and source control; losing or changing it makes encrypted fields unreadable. A clinical chatbot/provider directory and companion community remain unavailable, with the community screen explaining the missing safeguards.

## Setup (Windows, project root)

The existing `.venv` Python launcher points to a Python 3.11 installation that returns Access Denied on this machine. If a working Python 3.11.9 is available, repair/recreate the environment and install only if needed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The current Python 3.14 runtime starts the API and Spark. `backend/compat.py` exposes already installed pure-Python Kafka and NetworkX modules from the project venv on demand; the original venv and configuration remain untouched. TensorFlow from the Python 3.11 venv cannot be imported by Python 3.14 (`distutils` is unavailable), and there are no labelled infrastructure images or trained weights. Do not train on synthetic images or report model accuracy.

Install the encryption dependency from `requirements.txt`. Generate a key once, store it in a password manager or protected deployment secret, then set the same value on every start. Never commit the key:

```powershell
py -3.14 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
$env:SAFEWALK_ENCRYPTION_KEY = '<paste the generated key>'
```

The startup migration is additive and recorded in `schema_migrations`. If legacy plaintext sensitive fields exist and no key is configured, startup stops before serving requests so those fields are not silently left unencrypted. Existing account usernames/password hashes and report rows are retained; existing private values are encrypted in place when the key is supplied.

For a local demonstration that keeps the original SQLite database intact, launch from `C:\SafeWalk` with an isolated database and an explicitly named demo administrator:

```powershell
$env:SAFEWALK_DB = 'C:\SafeWalk\outputs\safewalk-demo.db'
$env:SAFEWALK_ADMIN_USERNAME = 'safewalk-admin'
$env:SAFEWALK_ENCRYPTION_KEY = '<paste the same protected key>'
py -3.14 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and register `safewalk-admin` to create the demo administrator. API documentation is at `/docs`. The normal database remains `datasets/processed/safewalk.db`; the example uses `outputs/safewalk-demo.db`. The road cache is selected separately with `SAFEWALK_ROAD_DB`. Keep the same `SAFEWALK_DB` value in any consumer/Spark terminal.

## Import the offline road graph

The importer reads but does not modify the source GeoJSON and refuses to overwrite an existing graph cache.

```powershell
py -3.14 -m geospatial.import_roads
```

Expect several minutes for the full 254 MB file, depending on disk speed. The output is `datasets/processed/roads.sqlite`; that cache has already been built in the current workspace. The app can be run without this import; road preview and route endpoints then explain that the cache is unavailable. The cached graph includes the first and last coordinate of each edge. The importer refuses to overwrite an existing cache.

Nearby facilities can be populated from the already-present local Overpass response without network access:

```powershell
py -3.14 -m geospatial.import_facilities
```

This reads the largest JSON file in `cache/` and writes facility rows to the derived road cache. The original cache and raw roads file are not modified. Current offline demo extraction produced 2,068 mapped facilities; OSM coverage and freshness vary.

## Place search and destination routing

The travel screen searches the local facility table first through `GET /api/places/search?q=...`. Cache misses use the public [Photon OpenStreetMap geocoder](https://github.com/komoot/photon), with a one-request-per-second process throttle and a short input debounce. Set `SAFEWALK_PLACE_SEARCH_URL` and `SAFEWALK_PLACE_SEARCH_USER_AGENT` to use an operator-managed Photon-compatible service. Search results are biased to the center computed from the existing Bengaluru road graph; the user's precise current location is not sent to the geocoder. The public service asks applications to keep usage reasonable and does not guarantee availability; it supports search-as-you-type, unlike the public [Nominatim endpoint, whose policy forbids autocomplete](https://operations.osmfoundation.org/policies/nominatim/). Search text is sent to Photon only when the local cache has no match. The travel and assistant screens disclose this and link to OpenStreetMap attribution. Incident-place search uses `local_only=true` and is never sent to an online geocoder. Search result coordinates stay in application state and are sent to the existing `/api/route` endpoint only after the user selects a suggestion. Previous exact searches are cached in the current browser tab and can be cleared. This does not provide general offline geocoding; an uncached place cannot be searched offline.

The offline facility cache does not contain full street addresses for every record, so those suggestions label the missing address explicitly. External results include address components when the provider supplies them. Provider outages and no-match results are shown without inventing a place or coordinates.

Travel offers selectable Walking, Bus, Metro and Mixed modes. Only walking is connected to a route provider. Bus, Metro and Mixed requests return actual SafeWalk walking alternatives and, when possible, mapped stops with walking connections; the API explicitly reports that live transit legs, service times and fares are unavailable. No transit itinerary is fabricated. A `geospatial.transit.TransitProvider` protocol is the integration point for a future provider.

The Start and Destination map buttons open a Leaflet location picker with OpenStreetMap tiles, map-click selection, a draggable pin, current-location permission request, Photon reverse geocoding and confirmation/cancel controls. Reverse-geocoding failures retain the selected point with a clearly approximate pin label. Place suggestions remain usable if the map library or map configuration fails. OSM tiles are online and best-effort, with visible attribution; they are not an offline map. Follow the [OpenStreetMap tile usage policy](https://operations.osmfoundation.org/policies/tiles/). The public Photon service can also be unavailable; see its [API documentation](https://github.com/komoot/photon/blob/master/docs/api-v1.md) and [project fair-use guidance](https://github.com/komoot/photon). The route-results preview remains the existing schematic SVG; the Leaflet map is used for location picking and is not yet drawing calculated route geometry.

## Kafka community report stream

The API writes each report to SQLite first. Kafka publication is best-effort, so a stopped broker does not lose the local report. The existing topic and broker defaults are retained. With the broker running:

```powershell
py -3.14 -m backend.kafka_pipeline
```

For a consumer demonstration, start the consumer in one terminal, then submit a report from the dashboard so the Kafka event has the expected report schema and location fields. The preserved standalone producer smoke test uses a legacy example shape and is not the full SafeWalk consumer schema. `SAFEWALK_KAFKA_BROKER` and `SAFEWALK_KAFKA_TOPIC` can override defaults; do not change them for the current local setup.

## Spark, ML and image modules

```powershell
py -3.14 -m big_data.spark_batch
py -3.14 -c "from applied_ml.condition_model import condition_score; print(condition_score([]))"
py -3.14 -c "from applied_ml.condition_model import cluster_reports, anomaly_detection; print(cluster_reports([])); print(anomaly_detection([]))"
py -3.14 -m deep_learning.train --data-dir deep_learning/data --model deep_learning/models/infrastructure.keras
py -3.14 -m deep_learning.infer path\to\real-infrastructure-image.jpg
```

Spark requires the existing PySpark/Java configuration. The full inference path requires TensorFlow, a compatible model at `deep_learning/models/infrastructure.keras`, and a validated class mapping. No labeled training dataset or trained weights are supplied; without them OpenCV validates the image and reports it unclassified. No accuracy is asserted.

## Tests and demonstration flow

Run the unit tests from the project root:

```powershell
py -3.14 -m unittest discover -s tests -v
node --test tests\test_travel_places.cjs
node --test tests\test_location_picker.cjs
node --test tests\test_auth_ui.cjs
py -3.14 -m unittest tests.test_database_profiles -v
```

Suggested demonstration: (1) register and log in; (2) save a profile and consent-confirmed emergency contact; (3) on Travel, choose current location or search for a starting place, enter a destination name such as “Manipal Hospital”, and select the correct suggestion; (4) compare the walking route and alternative; (5) submit a report by selecting a place or current location, then save a rating; (6) start then cancel the SOS countdown, then save an SOS and show `queued_local_only`; (7) disconnect the browser while leaving the page open, submit a report, reconnect and verify its retry; (8) use the configured admin account to review report status/heatmap; (9) run Kafka consumer and Spark batch commands below.

## Modules

| Area | Implementation | Current limitation |
|---|---|---|
| Backend | `backend/main.py`, `backend/store.py` | SQLite persistence; 30-day HttpOnly SameSite session cookie; stable Fernet key must be protected and backed up; password recovery has no delivery provider |
| Geospatial | `geospatial/import_roads.py`, `geospatial/routing.py`, `geospatial/place_search.py` | Place-name search uses local facilities first and public Photon on misses; public service may throttle or be unavailable. Routes use OSM road class and recent reports, not verified lighting, crowds or crime prediction |
| Big data | `backend/kafka_pipeline.py`, `big_data/spark_batch.py` | Kafka is best-effort; Spark needs a working Java/Spark environment |
| Applied ML | `applied_ml/condition_model.py` | Indicator is descriptive; not a trained predictive model; clustering is optional |
| Deep learning | `deep_learning/train.py`, `deep_learning/infer.py` | Training/evaluation/inference scripts and metric tests exist; a real run is blocked by missing labeled images and compatible TensorFlow runtime |
| Client | `web/index.html`, `android_app/` | Frontend scripts parse and HTTP app shell responds; browser interaction is not automated here; Android shell needs a Gradle project and SDK setup |

## Feature verification status

| Feature | Status after execution | Boundary |
|---|---|---|
| Registration, login, profile, contacts, preferences and dashboard | Isolated SQLite tests cover unique username/email, email login, profile/preferences, encrypted contact data and restart persistence; cookie session design stores only token digests in SQLite | Real-browser run for the expanded email/phone registration form is pending; password recovery has no delivery provider; loss of encryption key makes protected values unreadable |
| Home dashboard | HTTP root and embedded JavaScript verified; Chrome session restored the authenticated home after refresh and API restart | Accessibility review remains untested |
| Place search and location selection | Chrome verified Leaflet modal visibility, map click and pin creation, denied-location manual fallback, independent start/destination searches, confirmation into the matching fields, and route generation; HTTP checks returned map config and picker scripts | Marker drag was not conclusively browser-verified; no general offline geocoder; Photon and OSM tiles have no availability guarantee |
| Conversational assistant | Multi-turn HTTP checks passed, including a real local walking-route response and explicit-location-consent rejection | Deterministic rules, no LLM; current location must be selected per session; no offline chat; lighting and verified transit unavailable |
| Bengaluru route and alternative | Live API routed from selected “Cubbon Park Metro Station” to “Apollo Pharmacy” and returned 2 alternatives; walking and selectable transit-mode fallbacks returned 200 with no fake transit itinerary | Route-results preview remains schematic SVG rather than a map with route geometry; ETA is rough; no lighting/footfall data |
| Complaints and environmental intelligence | Live HTTP checks for anonymous tracking, duplicate warnings, confirmation, admin verification, heatmap and summary; unit tests cover private visibility | Photo/voice upload and spam throttling are absent; private reports are owner/token-only and never published to Kafka; submitted reports remain unverified until review |
| Reports, ratings, SOS and private journal | Unit tests cover report privacy, encrypted private locations/descriptions, owner-only contact/journal/SOS history and persistence across reinitialization | Photo/voice upload and spam throttling are absent; SMS composer handoff is unverified; encryption key operations/rotation require operator procedures |
| Nearby facilities | Live API returns cached OSM records | Cache has 2068 records, mostly generic public transport; coverage is incomplete |
| Admin RBAC and report review | Admin APIs were exercised over HTTP; ordinary accounts receive 403; environmental report status and review APIs work | Browser rendering not exercised; environment-based bootstrap; admin review is not independent official verification |
| AI explanation | Deterministic explanation tested | Template-based; no generative AI model |
| Kafka | Producer published an API test report to existing topic; consumer/idempotence tested earlier | One smoke event was appended; fixed group and no dead-letter queue |
| Spark | Batch job ran with verified category/day aggregates | Windows emitted UI-resource and winutils warnings despite exit code 0 |
| Applied ML | Score, DBSCAN and spatial anomaly candidate screen tested | Descriptive/unsupervised prototype; no labeled model or accuracy claims |
| Deep learning | Training/inference scripts and tests exist | Blocked: no real labeled images; TensorFlow fails to import under available Python 3.14; no model/accuracy claim |
| Android Java | Source structure inspected; build attempted | Not buildable here: no Gradle project/wrapper or Android SDK; plain `javac` lacks Android classes |
| Offline behavior | Service worker caches the place-picker helper and app shell; previously searched suggestions are retained for the current tab | Browser offline/reconnect behavior was not exercised; new place searches require the API and, on cache misses, network access to Photon; routes require backend; no native graph package |
| Health and wellbeing | Period, symptom and mood records use authenticated per-user SQLite rows encrypted with Fernet; input validation and record deletion are implemented | Browser flow for health record save/restore was not automated; no clinical validation, chatbot or counselor directory |
| Companion community | Explicitly unavailable placeholder | No identity verification, moderation, report/block system or safe matching |

## Architecture

```mermaid
flowchart LR
  U[Browser demo / Java Android shell] --> API[FastAPI]
  API --> DB[(SQLite local reports, users, ratings, SOS)]
  API --> RG[(Cached Bengaluru directed road graph + facilities)]
  RG --> RT[Dijkstra routing with OSM attributes and nearby reports]
  API --> KP[Kafka producer]
  KP --> KT[(safewalk-reports)]
  KT --> KC[Validating, idempotent Kafka consumer]
  KC --> DB
  DB --> SP[PySpark batch aggregation]
  DB --> ML[Condition indicator / DBSCAN prototype]
  IMG[Local image] --> CV[OpenCV + optional TensorFlow model hook]
```

## Research contribution and future scope

The prototype demonstrates a practical architecture for integrating community observations with a city pedestrian graph, preserving observation time and uncertainty, then processing the same events through streaming and batch paths. Future work: validated and consented local image datasets; calibrated, evaluated ML with ground truth; richer road accessibility/lighting data; broader verified facility data; PostGIS; production token/session security; SMS/cellular SOS delivery with acknowledgment; Android Room/WorkManager native sync; and field usability evaluation.

## Viva guide: four academic technologies

- **Big Data:** explain Kafka as the event ingestion layer, schema validation in the consumer, and Spark’s batch cleaning/grouping. Show a live event only if the broker is running; otherwise label the path unavailable.
- **Applied ML:** explain the environmental report score and optional haversine DBSCAN. State that no ground-truth labels or model performance are claimed.
- **Deep Learning:** explain OpenCV validation/preprocessing and TensorFlow inference hook. The current model is a prototype and cannot classify without compatible weights and validated labeled images.
- **Geospatial AI:** explain the Bengaluru OSM edge graph, local cache, nearest-node snapping, Dijkstra search and road-type weighted alternative. It assesses mapped infrastructure attributes and does not provide objective personal safety or crime prediction.
