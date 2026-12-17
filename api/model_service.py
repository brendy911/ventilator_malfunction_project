"""
api/model_service.py
====================
Загрузка финальной модели, инференс и SHAP-объяснение.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
# from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "final_histgradientboosting.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"

DROP_COLS = [
    "patient_id",
    "time",
    "target_future_6w_ai10",
    "target_future_12w_ai10",
]

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        url = URL.create(
            drivername="postgresql+psycopg2",
            username=os.getenv("POSTGRES_USER", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", "postgres"),
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            database=os.getenv("POSTGRES_DB", "ventilator_db"),
            query={"client_encoding": "utf8"},
        )
        _engine = create_engine(url, pool_pre_ping=True)
    return _engine


class ModelService:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.meta: dict[str, Any] = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.threshold: float = float(
            self.meta["thresholds"]["primary_fpr_lt_15"]["threshold"]
        )
        self.model_name: str = self.meta.get("model_name", "HistGradientBoosting")

        # Ожидаемые признаки
        self.expected_features: list[str] | None = None
        if hasattr(self.model, "feature_names_in_"):
            self.expected_features = list(self.model.feature_names_in_)
        elif "pre" in self.model.named_steps and hasattr(
            self.model.named_steps["pre"], "feature_names_in_"
        ):
            self.expected_features = list(
                self.model.named_steps["pre"].feature_names_in_
            )
        # Определяем числовые и категориальные колонки из препроцессора
        self.num_features: list[str] = []
        self.cat_features: list[str] = []
        self._pre = None
        self._clf = None

        if hasattr(self.model, "named_steps"):
            pre = self.model.named_steps.get("pre")
            clf = self.model.named_steps.get("clf")
            self._pre = pre
            self._clf = clf
            if pre is not None and hasattr(pre, "transformers_"):
                for name, _trans, cols in pre.transformers_:
                    if name == "num":
                        self.num_features = list(cols)
                    elif name == "cat":
                        self.cat_features = list(cols)

        # SHAP explainer (lazy)
        self._explainer = None

        # --- Прогрев модели на реальных данных (cold start) ---
        self._explainer = None
        try:
            warm_X = None
            try:
                # реальная строка из БД (уже с NaN, строками и т.д.)
                raw_feat, _ = self.fetch_latest_row("P001")
                warm_X = self._build_features_frame(raw_feat)
            except Exception:
                # fallback: репрезентативный dummy
                if self.expected_features:
                    dummy_dict = {
                        c: ("VCV" if c in self.cat_features else 0.0)
                        for c in self.expected_features
                    }
                    warm_X = pd.DataFrame([dummy_dict], columns=self.expected_features)
                    for c in self.num_features:
                        warm_X[c] = warm_X[c].astype("float64")
                    for c in self.cat_features:
                        warm_X[c] = warm_X[c].astype("string")

            if warm_X is not None:
                for _ in range(2):
                    _ = self.model.predict_proba(warm_X)
        except Exception:
            pass

    def _build_features_frame(self, payload: dict[str, Any]) -> pd.DataFrame:
        if self.expected_features is None:
            return pd.DataFrame([payload])

        num_vals = [
            float(payload.get(c)) if payload.get(c) is not None and not pd.isna(payload.get(c)) else np.nan
            for c in self.num_features
        ]
        cat_vals = [
            str(payload.get(c)) if payload.get(c) is not None and not pd.isna(payload.get(c)) else ""
            for c in self.cat_features
        ]

        num_df = pd.DataFrame([num_vals], columns=self.num_features, dtype="float64")
        cat_df = pd.DataFrame([cat_vals], columns=self.cat_features, dtype="string")
        X = pd.concat([num_df, cat_df], axis=1)
        return X

    def predict_from_features(self, features: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        X = self._build_features_frame(features)

        if self._pre is not None and self._clf is not None:
            X_t = self._pre.transform(X)
            prob = float(self._clf.predict_proba(X_t)[:, 1][0])
        else:
            prob = float(self.model.predict_proba(X)[:, 1][0])

        latency_ms = (time.perf_counter() - t0) * 1000
        pred = int(prob >= self.threshold)

        if prob < self.threshold * 0.6:
            risk = "low"
        elif prob < self.threshold:
            risk = "medium"
        else:
            risk = "high"

        return {
            "probability": round(prob, 6),
            "threshold": round(self.threshold, 4),
            "prediction": pred,
            "risk_level": risk,
            "model_name": self.model_name,
            "latency_ms": round(latency_ms, 3),
        }

    def fetch_latest_row(
        self, patient_id: str, time_str: str | None = None
    ) -> tuple[dict, str]:
        engine = get_engine()
        with engine.connect() as conn:
            if time_str:
                row = conn.execute(
                    text("""
                        SELECT * FROM enriched.model_dataset
                        WHERE patient_id = :pid AND "time" = :ts
                        LIMIT 1
                    """),
                    {"pid": patient_id, "ts": time_str},
                ).mappings().first()
            else:
                row = conn.execute(
                    text("""
                        SELECT * FROM enriched.model_dataset
                        WHERE patient_id = :pid
                        ORDER BY "time" DESC
                        LIMIT 1
                    """),
                    {"pid": patient_id},
                ).mappings().first()

        if row is None:
            raise LookupError(f"Данные для пациента {patient_id} не найдены")

        d = dict(row)
        row_time = str(d.get("time"))
        for c in DROP_COLS:
            d.pop(c, None)
        for k, v in list(d.items()):
            if isinstance(v, pd.Timestamp):
                d[k] = v.isoformat()
        return d, row_time

    def predict_by_patient(
        self, patient_id: str, time_str: str | None = None
    ) -> dict[str, Any]:
        features, row_time = self.fetch_latest_row(patient_id, time_str)
        out = self.predict_from_features(features)
        out["patient_id"] = patient_id
        out["time"] = row_time
        out["_raw_features"] = features
        return out

    def explain(self, features: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
        """SHAP-объяснение для одного окна."""
        import shap

        X = self._build_features_frame(features)
        pre = self.model.named_steps["pre"]
        clf = self.model.named_steps["clf"]
        X_t = pre.transform(X)

        try:
            feat_names = list(pre.get_feature_names_out())
        except Exception:
            feat_names = [f"f_{i}" for i in range(X_t.shape[1])]

        if self._explainer is None:
            self._explainer = shap.TreeExplainer(clf)

        shap_vals = self._explainer.shap_values(X_t)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        vals = np.asarray(shap_vals)[0]

        pairs = list(zip(feat_names, vals))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)

        result = []
        for name, val in pairs[:top_k]:
            clean_name = name.replace("num__", "").replace("cat__", "")
            result.append({
                "feature": clean_name,
                "shap_value": round(float(val), 6),
            })
        return result


# Глобальный синглтон
_service: ModelService | None = None


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service