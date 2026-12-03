# Local deployment and operations

## Required configuration

Copy .env.example to .env. Generate a Fernet key once and set SAFEWALK_ENCRYPTION_KEY. Back up the key separately from the database; key loss makes encrypted records unreadable. Set SAFEWALK_ADMIN_EMAIL and SAFEWALK_ADMIN_PASSWORD (12–128 characters) in the private .env file. On startup, the service creates or updates that account and demotes any other admin role. Public registration cannot grant administrator access. Never store production secrets in source control.

Keep SAFEWALK_DB and SAFEWALK_ROAD_DB on persistent storage and back up SQLite databases while the application is stopped or using SQLite's backup API. Road imports update the derived graph/facility cache; keep original source datasets separately.

## Web/API service

Install requirements in a compatible Python environment and launch with Uvicorn. FastAPI OpenAPI documentation is served at /docs. The checked-in application is a development demonstrator: before production, use HTTPS, a managed secret store, restricted network ingress, operational logs, database backup/restore procedures, session expiry/revocation policy, and abuse controls for anonymous submissions.

The API is same-origin and does not configure permissive CORS. Do not expose the development server or DEBUG reload mode to the public internet.

## Optional services

- Kafka: start a broker, configure SAFEWALK_KAFKA_BROKER/TOPIC, then run python -m backend.kafka_pipeline. Invalid events are stored in the local stream_dead_letters table with redacted key metadata.
- Spark: install Java and big_data/requirements.txt, then run python -m big_data.spark_batch. The batch exports its input to outputs/ and publishes environmental aggregates to the report database. Admin API access is required to read them.
- YOLO: install the PyTorch and Ultralytics dependencies from requirements.txt in a compatible environment. Run inference against actual labeled validation/test images before deployment; report held-out metrics only after test-split evaluation.
- Android: follow android_app/README.md. Debug uses a local development URL; releases require HTTPS and a configured base URL.

## Operational checks

Run Python and JavaScript tests from the project root. Verify /health/status, /docs, login/logout, user-level data ownership, admin role rejection, encryption-key availability, route graph loading, and provider availability in a staging environment. The current workspace has not run production deployment, live broker/Spark, YOLO inference, or Android device checks.
