"""
src/models/load_and_predict.py
==============================
Загрузка финальной модели с проверкой совместимости окружения,
валидацией схемы признаков и тестовым инференсом.

Запуск из корня проекта:
    python src/models/load_and_predict.py
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "final_histgradientboosting.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
REQ_PATH = MODELS_DIR / "requirements_versions.txt"

DROP_COLS = [
    "patient_id",
    "time",
    "target_future_6w_ai10",
    "target_future_12w_ai10",
]


def check_environment() -> None:
    """Сверить версии ключевых библиотек с сохранённым requirements_versions.txt."""
    if not REQ_PATH.exists():
        print("[WARN] requirements_versions.txt не найден.")
        return
    lines = REQ_PATH.read_text(encoding="utf-8").splitlines()
    stored = {}
    for line in lines:
        if "==" in line:
            k, v = line.split("==", 1)
            stored[k.strip()] = v.strip()

    critical = ["scikit-learn", "pandas", "numpy", "joblib"]
    for pkg in critical:
        if pkg in stored:
            try:
                cur = md.version(pkg)
            except md.PackageNotFoundError:
                cur = "NOT_INSTALLED"
            if cur != stored[pkg]:
                print(f"[WARN] {pkg}: сохранено {stored[pkg]}, сейчас {cur}")
            else:
                print(f"[OK]   {pkg}=={cur}")


def load_model_with_check() -> tuple:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"Метаданные не найдены: {META_PATH}")

    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    # Проверка, что загружен объект с нужными методами
    for method in ("predict_proba", "named_steps"):
        if not hasattr(model, method):
            raise TypeError(f"Загруженный объект не имеет метода {method}")

    # Проверка списка ожидаемых признаков (по named_steps['pre'].feature_names_in_)
    expected_features = None
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
    elif "pre" in model.named_steps and hasattr(model.named_steps["pre"], "feature_names_in_"):
        expected_features = list(model.named_steps["pre"].feature_names_in_)

    print(f"[OK] Модель загружена: {meta.get('model_name')}")
    print(f"[OK] Threshold (primary): {meta['thresholds']['primary_fpr_lt_15']['threshold']:.4f}")
    print(f"[OK] Ожидается признаков: {len(expected_features) if expected_features else 'N/A'}")
    return model, meta, expected_features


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
    print("=== LOAD & PREDICT CHECK ===")
    check_environment()
    model, meta, expected_features = load_model_with_check()

    # Берём 5 строк из enriched.model_dataset для проверки
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM enriched.model_dataset LIMIT 5", engine)
    engine.dispose()

    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    if expected_features is not None:
        missing = [c for c in expected_features if c not in X.columns]
        if missing:
            raise ValueError(f"Не хватает признаков: {missing[:10]}")
        X = X[expected_features]

    prob = model.predict_proba(X)[:, 1]
    thr = meta["thresholds"]["primary_fpr_lt_15"]["threshold"]
    pred = (prob >= thr).astype(int)

    out = df[["patient_id", "time"]].copy() if "time" in df.columns else pd.DataFrame(index=df.index)
    out["prob"] = np.round(prob, 4)
    out["pred"] = pred
    print("\nПример инференса (5 строк):")
    print(out.to_string(index=False))
    print("\n[OK] Проверка загрузки и инференса прошла успешно.")


if __name__ == "__main__":
    main()