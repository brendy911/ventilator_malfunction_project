"""
src/data/check_balance.py
=========================
Проверка баланса классов и базовых метрик в enriched.model_dataset.

Запуск:
    python src/data/check_balance.py
"""

from __future__ import annotations

import os
from pathlib import Path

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
    )
    return create_engine(url)


def main() -> None:
    engine = get_engine()
    with engine.connect() as conn:
        # 1. Баланс целевых переменных
        row = conn.execute(text("""
            SELECT
                COUNT(*)                        AS n,
                AVG(target_future_6w_ai10)      AS pos_6w,
                AVG(target_future_12w_ai10)     AS pos_12w,
                SUM(target_future_6w_ai10)::int AS n_pos_6w,
                SUM(target_future_12w_ai10)::int AS n_pos_12w
            FROM enriched.model_dataset
        """)).mappings().one()
        print("=== enriched.model_dataset ===")
        print(f"  n         = {row['n']}")
        print(f"  pos_6w    = {row['pos_6w']:.4f}  (n_pos={row['n_pos_6w']})")
        print(f"  pos_12w   = {row['pos_12w']:.4f}  (n_pos={row['n_pos_12w']})")

        # 2. Проверка, что числовые колонки живые (не все NaN)
        num_check = conn.execute(text("""
            SELECT
                COUNT(peak_press)    AS peak_press_nn,
                COUNT(compliance)    AS compliance_nn,
                COUNT(sp02)          AS sp02_nn,
                COUNT(heart_rate)    AS heart_rate_nn,
                COUNT("AI")            AS ai_nn,
                AVG("AI")              AS ai_mean,
                AVG(sp02)            AS sp02_mean
            FROM enriched.model_dataset
        """)).mappings().one()
        print("\n=== Non-null counts ключевых признаков ===")
        for k, v in num_check.items():
            print(f"  {k}: {v}")

        # 3. Распределение по пациентам
        pat = conn.execute(text("""
            SELECT COUNT(DISTINCT patient_id) AS n_patients
            FROM enriched.model_dataset
        """)).scalar()
        print(f"\n  Уникальных пациентов: {pat}")

    engine.dispose()


if __name__ == "__main__":
    main()