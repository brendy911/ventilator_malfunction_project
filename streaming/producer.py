"""
streaming/producer.py
=====================
Kafka Producer: читает окна из features.key_features и асинхронно
отправляет их в топик ventilator-features.

Маршрутизация: key = patient_id (все события пациента в одну партицию).
Идемпотентность + повторы + асинхронная отправка с callback.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

TOPIC = "ventilator-features"

PRODUCER_CONFIG = {
    "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    "enable.idempotence": True,
    "acks": "all",
    "retries": 10,
    "linger.ms": 10,
    "compression.type": "gzip",
    "client.id": "ventilator-producer",
}


def ensure_topic(bootstrap: str, topic: str, partitions: int = 3) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        print(f"[OK] Топик {topic} уже существует.")
        return
    fs = admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
    for t, f in fs.items():
        try:
            f.result()
            print(f"[OK] Топик {t} создан (partitions={partitions}).")
        except Exception as e:
            print(f"[WARN] Не удалось создать топик {t}: {e}")


def get_engine():
    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "postgres"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "ventilator_db"),
        query={"client_encoding": "utf8"},
    )
    return create_engine(url)


def delivery_report(err, msg):
    if err is not None:
        print(f"[ERROR] delivery failed: {err}")
    else:
        print(f"[OK] delivered to {msg.topic()} [{msg.partition()}] @ offset {msg.offset()}")


def main(limit: int = 50) -> None:
    engine = get_engine()
    df = pd.read_sql(
        text("""
            SELECT patient_id, "time", ai, ai_roll1h_mean, peak_press,
                   compliance, sp02, heart_rate, stress_index,
                   tidal_volume, mismatch_binary
            FROM features.key_features
            ORDER BY "time" DESC
            LIMIT :lim
        """),
        engine,
        params={"lim": limit},
    )
    engine.dispose()
    print(f"Прочитано строк из БД: {len(df)}")

    bootstrap = PRODUCER_CONFIG["bootstrap.servers"]
    ensure_topic(bootstrap, TOPIC, partitions=3)
    producer = Producer(PRODUCER_CONFIG)

    sent = 0
    for _, row in df.iterrows():
        payload = {
            "patient_id": row["patient_id"],
            "time": str(row["time"]),
            "ai": None if pd.isna(row["ai"]) else float(row["ai"]),
            "ai_roll1h_mean": None if pd.isna(row["ai_roll1h_mean"]) else float(row["ai_roll1h_mean"]),
            "peak_press": None if pd.isna(row["peak_press"]) else float(row["peak_press"]),
            "compliance": None if pd.isna(row["compliance"]) else float(row["compliance"]),
            "sp02": None if pd.isna(row["sp02"]) else float(row["sp02"]),
            "heart_rate": None if pd.isna(row["heart_rate"]) else float(row["heart_rate"]),
            "stress_index": None if pd.isna(row["stress_index"]) else float(row["stress_index"]),
            "tidal_volume": None if pd.isna(row["tidal_volume"]) else float(row["tidal_volume"]),
            "mismatch_binary": int(row["mismatch_binary"]) if not pd.isna(row["mismatch_binary"]) else 0,
        }
        producer.produce(
            TOPIC,
            key=str(row["patient_id"]).encode("utf-8"),
            value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            callback=delivery_report,
        )
        producer.poll(0)
        sent += 1

    producer.flush(timeout=30)
    print(f"\nОтправлено сообщений: {sent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    main(limit=args.limit)