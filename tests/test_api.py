"""
tests/test_api.py
=================
Тесты FastAPI-сервиса (используют TestClient — сервер uvicorn запускать не обязательно).
"""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] in ("ok", "degraded")
    assert data["model_loaded"] is True


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.json()
    assert data["model_name"] == "HistGradientBoostingClassifier"
    assert 0 < data["threshold_primary"] < 1
    assert data["metrics_pr_auc"] > 0.8


def test_predict_validation_empty():
    # ни patient_id, ни features не переданы → 422
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_predict_by_patient_p001():
    r = client.post("/predict", json={"patient_id": "P001"})
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["probability"] <= 1.0
    assert data["prediction"] in (0, 1)
    # Санитарный предел для первого вызова в новом потоке TestClient (OpenMP cold-start)
    assert data["latency_ms"] < 500


def test_model_latency_direct():
    """Latency самой модели на одном окне (без HTTP/TestClient оверхеда)."""
    import numpy as np
    from api.model_service import get_model_service

    svc = get_model_service()
    raw, _ = svc.fetch_latest_row("P001")

    # 7 вызовов: первые 2 — прогрев OpenMP-пула в этом потоке, медиана по оставшимся 5
    lat = [svc.predict_from_features(raw)["latency_ms"] for _ in range(7)]
    median_ms = float(np.median(lat[2:]))
    assert median_ms < 50, f"Median model latency {median_ms:.2f} ms >= 50"


def test_predict_unknown_patient():
    r = client.post("/predict", json={"patient_id": "UNKNOWN_999"})
    assert r.status_code == 404


def test_explain_patient_p001():
    r = client.post("/explain", json={"patient_id": "P001"})
    assert r.status_code == 200
    data = r.json()
    assert "top_features" in data
    assert len(data["top_features"]) > 0
    for item in data["top_features"]:
        assert "feature" in item and "shap_value" in item