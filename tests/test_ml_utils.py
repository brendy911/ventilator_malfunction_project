"""Unit-тесты для утилит из src/models/final_model.py."""

import numpy as np

from src.models.final_model import compute_metrics, is_apparatus_col, pick_thresholds


def test_compute_metrics_perfect():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y_true, y_prob, thr=0.5)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["fpr"] == 0.0
    assert m["roc_auc"] == 1.0


def test_pick_thresholds_returns_three_variants():
    rng = np.random.RandomState(42)
    y_true = rng.binomial(1, 0.25, 2000)
    y_prob = np.clip(y_true * 0.4 + rng.rand(2000) * 0.6, 0, 1)
    thrs = pick_thresholds(y_true, y_prob)
    assert "best_f2" in thrs and "recall_ge_85" in thrs and "fpr_lt_15" in thrs
    assert 0 < thrs["best_f2"]["threshold"] < 1


def test_is_apparatus_col():
    assert is_apparatus_col("AI") is True
    assert is_apparatus_col("AI_roll1h_mean") is True
    assert is_apparatus_col("mismatch_binary") is True
    assert is_apparatus_col("sp02") is False
    assert is_apparatus_col("daily_propofol") is False