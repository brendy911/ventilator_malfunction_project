"""
api/main.py
===========
FastAPI-сервис инференса модели прогнозирования скрытой неисправности ИВЛ.

Запуск локально:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Документация Swagger: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import redis
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from api.model_service import get_model_service, get_engine
from api.schemas import (
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictByFeaturesRequest,
    PredictByPatientRequest,
    PredictResponse,
)

BASE_DIR = Path(__file__).resolve().parents[1]
META_PATH = BASE_DIR / "models" / "model_metadata.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Прогреваем модель при старте
    get_model_service()
    yield


app = FastAPI(
    title="Ventilator Hidden Malfunction Detection API",
    version="1.0.0",
    description="Сервис прогнозирования риска скрытой неисправности/рассогласования «аппарат ИВЛ — пациент».",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _clean_predict(res: dict[str, Any]) -> dict[str, Any]:
    res = dict(res)
    res.pop("_raw_features", None)
    return res


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    model_ok = True
    db_ok = None
    redis_ok = None
    try:
        get_model_service()
    except Exception:
        model_ok = False

    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
        engine.dispose()
    except Exception:
        db_ok = False

    try:
        r = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            socket_connect_timeout=1,
        )
        r.ping()
        redis_ok = True
    except Exception:
        redis_ok = False

    status = "ok" if (model_ok and db_ok) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=model_ok,
        db_connected=db_ok,
        redis_connected=redis_ok,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
def model_info() -> ModelInfoResponse:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    primary = meta["thresholds"]["primary_fpr_lt_15"]
    rec85 = meta["thresholds"].get("recall_ge_85")
    test_m = meta.get("test_metrics_at_primary", {})

    return ModelInfoResponse(
        model_name=meta.get("model_name", "HistGradientBoosting"),
        target=meta.get("target", "target_future_6w_ai10"),
        threshold_primary=float(primary["threshold"]),
        threshold_recall_85=float(rec85["threshold"]) if rec85 else None,
        metrics_pr_auc=test_m.get("pr_auc"),
        metrics_roc_auc=test_m.get("roc_auc"),
        metrics_recall=primary.get("recall"),
        metrics_fpr=primary.get("fpr"),
        latency_ms_p95=meta.get("latency_ms_p95"),
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictByPatientRequest | None = None, body: PredictByFeaturesRequest | None = None):
    """
    Универсальный эндпоинт:
    - если передан `patient_id` (query/body PredictByPatientRequest) — берём последнее окно из БД;
    - если передан `features` (body PredictByFeaturesRequest) — считаем по присланным признакам.
    """
    service = get_model_service()

    if body is not None and body.features:
        res = service.predict_from_features(body.features)
        return PredictResponse(**res)

    if req is not None and req.patient_id:
        try:
            res = service.predict_by_patient(req.patient_id, req.time)
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e))
        res = _clean_predict(res)
        return PredictResponse(**res)

    raise HTTPException(status_code=422, detail="Нужно передать patient_id или features")


@app.post("/explain", response_model=ExplainResponse, tags=["inference"])
def explain(req: PredictByPatientRequest):
    """Возвращает прогноз + top-k SHAP-факторов для пациента."""
    service = get_model_service()
    try:
        res = service.predict_by_patient(req.patient_id, req.time)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))

    raw = res.pop("_raw_features", None)
    if raw is None:
        raise HTTPException(status_code=500, detail="Не удалось получить признаки для объяснения")

    top = service.explain(raw, top_k=5)
    res["top_features"] = top
    return ExplainResponse(**res)