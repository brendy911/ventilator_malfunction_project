"""
streaming/consumer.py
=====================
Kafka Consumer Group с ручным коммитом offset.
Смещение коммитится ТОЛЬКО после успешной записи в PostgreSQL.
Запись идемпотентна (ON CONFLICT DO NOTHING по (patient_id, time)).
"""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path

from confluent_kafka import Consumer, KafkaError
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

TOPIC = "ventilator-features"
GROUP_ID = "ventilator-consumer-group"

CONSUMER_CONFIG = {
    "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    "group.id": GROUP_ID,
    "enable.auto.commit": False,
    "auto.offset.reset": "earliest",
}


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


def ensure_sink_table(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS features.stream_features (
                patient_id TEXT NOT NULL,
                "time" TIMESTAMPTZ NOT NULL,
                ai DOUBLE PRECISION,
                ai_roll1h_mean DOUBLE PRECISION,
                peak_press DOUBLE PRECISION,
                compliance DOUBLE PRECISION,
                sp02 DOUBLE PRECISION,
                heart_rate DOUBLE PRECISION,
                stress_index DOUBLE PRECISION,
                tidal_volume DOUBLE PRECISION,
                mismatch_binary INTEGER,
                processed_at TIMESTAMPTZ DEFAULT NOW(),
                PRIMARY KEY (patient_id, "time")
            )
        """))
    print("[OK] Таблица features.stream_features готова.")


def process_message(msg, engine) -> None:
    payload = json.loads(msg.value().decode("utf-8"))
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO features.stream_features (
                    patient_id, "time", ai, ai_roll1h_mean, peak_press,
                    compliance, sp02, heart_rate, stress_index,
                    tidal_volume, mismatch_binary
                )
                VALUES (
                    :patient_id, :time, :ai, :ai_roll1h_mean, :peak_press,
                    :compliance, :sp02, :heart_rate, :stress_index,
                    :tidal_volume, :mismatch_binary
                )
                ON CONFLICT (patient_id, "time") DO NOTHING
            """),
            payload,
        )


def main() -> None:
    engine = get_engine()
    ensure_sink_table(engine)

    consumer = Consumer(CONSUMER_CONFIG)
    consumer.subscribe([TOPIC])
    print(f"[OK] Consumer подписан на {TOPIC}, group={GROUP_ID}")

    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    processed = 0
    try:
        while running:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                print(f"[ERROR] {msg.error()}")
                continue

            try:
                process_message(msg, engine)
                consumer.commit(message=msg, asynchronous=False)
                processed += 1
                print(f"[OK] processed {msg.topic()}[{msg.partition()}] "
                      f"offset={msg.offset()} (total={processed})")
            except Exception as e:
                print(f"[WARN] Ошибка обработки offset={msg.offset()}: {e}. "
                      f"Смещение не закоммичено — сообщение будет обработано повторно.")
    finally:
        consumer.close()
        engine.dispose()
        print(f"\nConsumer остановлен. Обработано сообщений: {processed}")


if __name__ == "__main__":
    main()