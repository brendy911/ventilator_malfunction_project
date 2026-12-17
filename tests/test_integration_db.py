"""Интеграционные тесты: БД, слои данных, модель и баланс классов."""

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


def _get_engine():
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


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _get_engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return eng
    except Exception as e:
        pytest.skip(f"PostgreSQL недоступен: {e}")


def test_layers_exist(engine):
    with engine.connect() as conn:
        schemas = {r[0] for r in conn.execute(text(
            "SELECT schema_name FROM information_schema.schemata"
        ))}
    for s in ("raw", "cleaned", "features", "enriched"):
        assert s in schemas


def test_enriched_dataset_shape_and_balance(engine):
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT COUNT(*) AS n,
                   COUNT(DISTINCT patient_id) AS patients,
                   AVG(target_future_6w_ai10) AS pos_6w
            FROM enriched.model_dataset
        """)).mappings().one()
    assert row["n"] == 100459
    assert row["patients"] == 155
    assert 0.20 < row["pos_6w"] < 0.30


def test_stream_features_idempotent(engine):
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT COUNT(*) AS total,
                   COUNT(DISTINCT (patient_id, "time")) AS uniq
            FROM features.stream_features
        """)).mappings().one()
    assert row["total"] == row["uniq"]


def test_model_artifacts_exist():
    models_dir = BASE_DIR / "models"
    assert (models_dir / "final_histgradientboosting.joblib").exists()
    assert (models_dir / "model_metadata.json").exists()
    assert (models_dir / "requirements_versions.txt").exists()