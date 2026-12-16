"""
src/data/load_to_postgres.py
============================
Загрузка сырых файлов RAMIC-I (.tab) и Clarus (.csv) в PostgreSQL (Raw Layer).

Запуск:
    python src/data/load_to_postgres.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
RAMIC_DIR = BASE_DIR / "data" / "raw" / "ramic"
CLARUS_DIR = BASE_DIR / "data" / "raw" / "clarus"
SCHEMA_SQL = BASE_DIR / "sql" / "schema.sql"

load_dotenv(BASE_DIR / ".env")


def get_env() -> dict[str, str]:
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": os.getenv("POSTGRES_PORT", "5432"),
        "db": os.getenv("POSTGRES_DB", "ventilator_db"),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", "postgres"),
    }


def make_url(cfg: dict[str, str], dbname: str | None = None) -> URL:
    return URL.create(
        drivername="postgresql+psycopg2",
        username=cfg["user"],
        password=cfg["password"],
        host=cfg["host"],
        port=int(cfg["port"]),
        database=dbname or cfg["db"],
    )


def ensure_database(cfg: dict[str, str]) -> None:
    """Создать БД, если её ещё нет."""
    admin_engine = create_engine(make_url(cfg, dbname="postgres"), isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :db"),
            {"db": cfg["db"]},
        ).scalar()
        if not exists:
            print(f"[DB] Создаём базу данных {cfg['db']}...")
            conn.execute(text(f'CREATE DATABASE "{cfg["db"]}"'))
        else:
            print(f"[DB] База данных {cfg['db']} уже существует.")
    admin_engine.dispose()


def detect_sep(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    return ";" if ";" in header and header.count(";") >= header.count("\t") else "\t"


def read_raw_as_str(path: Path, force_sep: str | None = None) -> pd.DataFrame:
    sep = force_sep or detect_sep(path)
    return pd.read_csv(
        path,
        sep=sep,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        low_memory=False,
    )


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Привести имена колонок к нижнему регистру и snake_case под DDL raw.*."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename = {
        "hear_rate": "heart_rate",
        "vmode1": "vm_mode",
        "conjugated_bilirubin": "conjugated_bilirubin",
        "po2": "po2",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    return df


def load_table(engine, df: pd.DataFrame, schema: str, table: str) -> None:
    with engine.begin() as conn:
        conn.execute(text(f'TRUNCATE TABLE "{schema}"."{table}"'))
    df.to_sql(
        name=table,
        con=engine,
        schema=schema,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )
    print(f"  [OK] {schema}.{table}: загружено {len(df)} строк")


def main() -> None:
    cfg = get_env()
    print(f"[CFG] host={cfg['host']} port={cfg['port']} db={cfg['db']} user={cfg['user']}")
    ensure_database(cfg)

    engine = create_engine(make_url(cfg))
    with engine.begin() as conn:
        sql_text = SCHEMA_SQL.read_text(encoding="utf-8")
        conn.exec_driver_sql(sql_text)
    print("[SQL] Схемы и таблицы Raw Layer созданы.")

    # --- RAMIC ---
    ramic_files = {
        "respiratory": RAMIC_DIR / "ramic_respiratorydata.tab",
        "asynchrony": RAMIC_DIR / "ramic_asynchronydata.tab",
        "daily_clinical": RAMIC_DIR / "ramic_dailyclinicaldata.tab",
        "demographic": RAMIC_DIR / "ramic_demographicdata.tab",
        "analytical": RAMIC_DIR / "ramic_analyticaldata.tab",
    }
    for table, path in ramic_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Нет файла: {path}")
        # demographic идёт через ';', остальные .tab — через \t, detect_sep справится
        df = normalize_cols(read_raw_as_str(path))
        load_table(engine, df, "raw", table)

    # --- Clarus ---
    for table in ("train", "tester"):
        path = CLARUS_DIR / f"{table}.csv"
        if path.exists():
            df = normalize_cols(read_raw_as_str(path, force_sep=","))
            load_table(engine, df, "raw", f"clarus_{table}")
        else:
            print(f"[WARN] Нет файла: {path}")

    # Контроль
    print("\n[VERIFY] Количество строк в raw.*:")
    with engine.connect() as conn:
        for t in (
            "respiratory", "asynchrony", "daily_clinical",
            "demographic", "analytical", "clarus_train", "clarus_tester",
        ):
            n = conn.execute(text(f'SELECT COUNT(*) FROM raw."{t}"')).scalar()
            print(f"  raw.{t}: {n}")

    engine.dispose()
    print("\nГотово: Raw Layer загружен.")


if __name__ == "__main__":
    main()