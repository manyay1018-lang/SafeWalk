
from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    "safewalk-reports",
    bootstrap_servers="localhost:9092",
    auto_offset_reset="earliest",
    enable_auto_commit=False,
    group_id="safewalk-test-group",
    value_deserializer=lambda value: json.loads(value.decode("utf-8"))
)

print("Waiting for SafeWalk reports...")

for message in consumer:
    print("Received SafeWalk Report:")
    print(message.value)
    break

consumer.close()
