
from kafka import KafkaProducer
import json

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda value: json.dumps(value).encode("utf-8")
)

road_report = {
    "report_id": 1,
    "hazard": "broken_streetlight",
    "location": "Peenya, Bengaluru",
    "severity": "high"
}

producer.send("safewalk-reports", road_report)
producer.flush()
producer.close()

print("SafeWalk report sent to Kafka successfully!")
