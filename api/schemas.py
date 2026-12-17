"""
api/schemas.py
==============
Pydantic-схемы запросов и ответов FastAPI.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictByPatientRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, description="ID пациента, например P001")
    time: str | None = Field(
        default=None,
        description="ISO-время окна. Если не задано — берётся последнее окно пациента.",
    )


class PredictByFeaturesRequest(BaseModel):
    features: dict[str, Any] = Field(
        ..., description="Словарь признаков (имена колонок enriched.model_dataset)."
    )


class PredictResponse(BaseModel):
    patient_id: str | None = None
    time: str | None = None
    probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    prediction: Literal[0, 1]
    risk_level: Literal["low", "medium", "high"]
    model_name: str
    latency_ms: float


class ExplainResponse(PredictResponse):
    top_features: list[dict[str, Any]]


class ModelInfoResponse(BaseModel):
    model_name: str
    target: str
    threshold_primary: float
    threshold_recall_85: float | None = None
    metrics_pr_auc: float | None = None
    metrics_roc_auc: float | None = None
    metrics_recall: float | None = None
    metrics_fpr: float | None = None
    latency_ms_p95: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    db_connected: bool | None = None
    redis_connected: bool | None = None

class PredictRequest(BaseModel):
    patient_id: str | None = None
    time: str | None = None
    features: dict[str, Any] | None = None

