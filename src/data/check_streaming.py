"""
src/data/check_streaming.py
===========================
Проверка таблицы features.stream_features:
- общее число строк
- число уникальных (patient_id, time)
- число дубликатов
- пример последних 5 записей
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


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


def main() -> None:
    engine = get_engine()
    with engine.connect() as conn:
        total, unique = conn.execute(text("""
            SELECT
                COUNT(*) AS total,
                COUNT(DISTINCT (patient_id, "time")) AS unique_keys
            FROM features.stream_features
        """)).one()

        print(f"Всего строк       : {total}")
        print(f"Уникальных ключей : {unique}")
        print(f"Дубликатов        : {total - unique}")

        df = pd.read_sql(text("""
            SELECT patient_id, "time", ai, ai_roll1h_mean, peak_press,
                   compliance, sp02, heart_rate, mismatch_binary, processed_at
            FROM features.stream_features
            ORDER BY processed_at DESC
            LIMIT 5
        """), conn)
        print("\nПоследние 5 записей:")
        print(df.to_string(index=False))

    engine.dispose()


if __name__ == "__main__":
    main()