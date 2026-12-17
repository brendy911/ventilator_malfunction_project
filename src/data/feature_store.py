"""
src/data/feature_store.py
=========================
Блок 4.1: Offline Feature Store (PostgreSQL) + Online Feature Store (Redis)
+ Python API + WebScraping обогащение.

Запуск из корня проекта:
    python src/data/feature_store.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import redis
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

SQL_PATH = BASE_DIR / "sql" / "feature_store.sql"


def get_engine():
    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "postgres"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "ventilator_db"),
    )
    return create_engine(url)


def get_redis() -> redis.Redis:
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
    )


# ---------------------------------------------------------------------------
# Offline Feature Store: PostgreSQL
# ---------------------------------------------------------------------------
def init_offline_store(engine) -> None:
    sql_text = SQL_PATH.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.exec_driver_sql(sql_text)
    print("[OK] Схема features.key_features и SQL-функции созданы.")


def populate_offline_store(engine) -> int:
    with engine.begin() as conn:
        n = conn.execute(text("SELECT features.populate_key_features()")).scalar()
    print(f"[OK] Заполнено/обновлено строк в features.key_features: {n}")
    return int(n or 0)


# ---------------------------------------------------------------------------
# Online Feature Store: Redis (materialization)
# ---------------------------------------------------------------------------
def materialize_to_redis(engine, r: redis.Redis) -> int:
    """
    Материализовать последнюю запись каждого пациента из features.key_features в Redis.
    Ключ: fs:patient:{patient_id} -> hash с полями признаков.
    Также поддерживаем sorted set по времени для истории (опционально).
    """
    query = text("""
                 SELECT DISTINCT
                 ON (patient_id)
                     patient_id, "time", ai, ai_roll1h_mean, peak_press,
                     compliance, sp02, heart_rate, stress_index,
                     tidal_volume, mismatch_binary
                 FROM features.key_features
                 ORDER BY patient_id, "time" DESC
                 """)
    df = pd.read_sql(query, engine)
    pipe = r.pipeline()
    n = 0
    for _, row in df.iterrows():
        key = f"fs:patient:{row['patient_id']}"
        mapping = {
            "time": str(row["time"]),
            "ai": "" if pd.isna(row["ai"]) else float(row["ai"]),
            "ai_roll1h_mean": "" if pd.isna(row["ai_roll1h_mean"]) else float(row["ai_roll1h_mean"]),
            "peak_press": "" if pd.isna(row["peak_press"]) else float(row["peak_press"]),
            "compliance": "" if pd.isna(row["compliance"]) else float(row["compliance"]),
            "sp02": "" if pd.isna(row["sp02"]) else float(row["sp02"]),
            "heart_rate": "" if pd.isna(row["heart_rate"]) else float(row["heart_rate"]),
            "stress_index": "" if pd.isna(row["stress_index"]) else float(row["stress_index"]),
            "tidal_volume": "" if pd.isna(row["tidal_volume"]) else float(row["tidal_volume"]),
            "mismatch_binary": int(row["mismatch_binary"]) if not pd.isna(row["mismatch_binary"]) else 0,
        }
        pipe.hset(key, mapping=mapping)
        # индекс всех пациентов
        pipe.sadd("fs:patients", row["patient_id"])
        n += 1
    pipe.execute()
    print(f"[OK] В Redis материализовано {n} последних записей (ключи fs:patient:*).")
    return n


# ---------------------------------------------------------------------------
# Python API для чтения Online-признаков
# ---------------------------------------------------------------------------
def get_online_features(patient_id: str, r: redis.Redis | None = None) -> dict | None:
    """Получить последние online-признаки пациента из Redis."""
    r = r or get_redis()
    key = f"fs:patient:{patient_id}"
    data = r.hgetall(key)
    if not data:
        return None
    out = {}
    for k, v in data.items():
        if v == "" or v is None:
            out[k] = None
        elif k in ("mismatch_binary",):
            out[k] = int(v)
        elif k == "time":
            out[k] = v
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


# ---------------------------------------------------------------------------
# WebScraping обогащение (пример по теме ИВЛ / асинхронии)
# ---------------------------------------------------------------------------
def web_enrichment(engine) -> None:
    """
    Простое обогащение: берём публичную страницу (например, Wikipedia)
    по теме асинхронии/ИВЛ, извлекаем заголовок и первый абзац,
    сохраняем в features.web_enrichment.
    """
    url = "https://en.wikipedia.org/wiki/Mechanical_ventilation"
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.find("h1").get_text(strip=True) if soup.find("h1") else ""
        first_p = soup.find("p")
        summary = first_p.get_text(" ", strip=True)[:1000] if first_p else ""
        print(f"[OK] WebScraping: {title} — {len(summary)} символов")
    except Exception as e:
        title, summary = "Mechanical ventilation", f"Fallback (web error: {e})"
        print(f"[WARN] WebScraping недоступен: {e}. Используем fallback.")

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS features.web_enrichment (
                id SERIAL PRIMARY KEY,
                source_url TEXT,
                title TEXT,
                summary TEXT,
                fetched_at TIMESTAMPTZ DEFAULT NOW()
            )
        """))
        conn.execute(
            text("""
                INSERT INTO features.web_enrichment (source_url, title, summary)
                VALUES (:url, :title, :summary)
            """),
            {"url": url, "title": title, "summary": summary},
        )
    print("[OK] Результат web-обогащения сохранён в features.web_enrichment.")


def main() -> None:
    print("=== 4.1 FEATURE STORE + ONLINE STORE (REDIS) ===")
    engine = get_engine()
    r = get_redis()
    r.ping()
    print("[OK] Подключение к Redis работает.")

    init_offline_store(engine)
    n = populate_offline_store(engine)
    materialize_to_redis(engine, r)

    # Демонстрация чтения через Python API
    patients = list(r.smembers("fs:patients"))
    if patients:
        pid = patients[0]
        feat = get_online_features(pid, r)
        print(f"\n[API] Пример online-признаков для {pid}:")
        print(json.dumps(feat, indent=2, ensure_ascii=False))

    web_enrichment(engine)
    engine.dispose()
    print("\nГотово: Feature Store (offline + online) и обогащение настроены.")


if __name__ == "__main__":
    main()