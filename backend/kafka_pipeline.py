"""Kafka producer and report consumer helpers. Broker configuration stays local/default."""
from __future__ import annotations

import json
import os
import base64
from datetime import datetime, timezone

from backend import store

BROKER = os.getenv("SAFEWALK_KAFKA_BROKER", "localhost:9092")
TOPIC = os.getenv("SAFEWALK_KAFKA_TOPIC", "safewalk-reports")


def _decode_event(value: bytes) -> dict:
    try:
        parsed=json.loads(value.decode("utf-8"))
        return parsed if isinstance(parsed,dict) else {"_invalid_event":parsed}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"_decode_error":str(exc),"_raw_base64":base64.b64encode(value).decode("ascii")}


def publish_report(report: dict) -> bool:
    try:
        from kafka import KafkaProducer
    except ImportError:
        from backend.compat import append_project_venv_site_packages
        append_project_venv_site_packages()
        from kafka import KafkaProducer
    producer = KafkaProducer(bootstrap_servers=BROKER, value_serializer=lambda value: json.dumps(value).encode("utf-8"))
    try:
        producer.send(TOPIC, report).get(timeout=5)
        producer.flush(timeout=5)
        return True
    finally:
        producer.close()


def consume_once(timeout_ms: int = 3000) -> list[dict]:
    try:
        from kafka import KafkaConsumer
    except ImportError:
        from backend.compat import append_project_venv_site_packages
        append_project_venv_site_packages()
        from kafka import KafkaConsumer
    store.initialize()
    consumer = KafkaConsumer(TOPIC, bootstrap_servers=BROKER, auto_offset_reset="earliest", enable_auto_commit=False,
                             group_id="safewalk-processor-v1", value_deserializer=_decode_event,
                             consumer_timeout_ms=timeout_ms)
    try:
        events=[]
        handled = 0
        for message in consumer:
            event=message.value
            try:
                if not isinstance(event, dict):
                    raise ValueError("Kafka event must be a JSON object")
                process_report(event)
                events.append(event)
            except Exception as exc:
                # Persist malformed/poison events before advancing their offset.
                event_keys=sorted(map(str,event.keys()))[:50] if isinstance(event,dict) else [type(event).__name__]
                with store.connect() as db:
                    db.execute(
                        "INSERT OR IGNORE INTO stream_dead_letters VALUES(?,?,?,?,?,?,?)",
                        (f"{message.topic}:{message.partition}:{message.offset}",
                         message.topic, message.partition, message.offset,
                         str(exc)[:500], json.dumps({"event_keys": event_keys}),
                         datetime.now(timezone.utc).isoformat()),
                    )
            handled += 1
        if handled:
            consumer.commit()
        return events
    finally:
        consumer.close()


def process_report(event: dict) -> None:
    """Validate and idempotently persist a consumed community-report event."""
    report_id=str(event.get("report_id") or event.get("id") or "")
    category=str(event.get("category") or "").strip()
    observation_kind=str(event.get("observation_kind") or "environmental")
    description=str(event.get("description") or "")
    if observation_kind != "environmental":
        raise ValueError("Only environmental observations may be consumed from the shared topic")
    latitude=float(event["latitude"]); longitude=float(event["longitude"])
    severity=int(event.get("severity",2))
    if not report_id or len(report_id)>100 or not category or len(category)>64 or len(description)>1000 or not (-90<=latitude<=90 and -180<=longitude<=180) or not (1<=severity<=5):
        raise ValueError("Kafka report failed SafeWalk schema validation")
    created=str(event.get("created_at") or datetime.now(timezone.utc).isoformat())
    observed=str(event.get("observed_at") or created)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO reports(id,category,description,latitude,longitude,severity,observed_at,created_at,sync_status,observation_kind,image_label) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (report_id,category,description,latitude,longitude,severity,observed,created,"kafka_processed",observation_kind,str(event.get("image_label") or "")[:120]))
        db.execute("UPDATE reports SET sync_status='kafka_processed' WHERE id=?",(report_id,))
        db.execute("INSERT OR IGNORE INTO stream_events VALUES(?,?,?)",
                   (report_id,datetime.now(timezone.utc).isoformat(),json.dumps(event,ensure_ascii=False)))


if __name__ == "__main__":
    events=consume_once(10_000)
    print(f"Validated {len(events)} SafeWalk reports from {TOPIC} at {BROKER}")
