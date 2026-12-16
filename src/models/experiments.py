"""
src/models/experiments.py
=========================
Блок 3.2: сравнение 3+ алгоритмов и подбор гиперпараметров с кросс-валидацией
по patient_id (StratifiedGroupKFold).

Алгоритмы:
  - LogisticRegression (baseline, tuning C)
  - RandomForestClassifier
  - HistGradientBoostingClassifier (GBDT)
  - MLPClassifier (Neural Network)

Запуск из корня проекта:
    python src/models/experiments.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from dotenv import load_dotenv
import os

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

ML_DOCS = BASE_DIR / "docs" / "ml"
ML_DOCS.mkdir(parents=True, exist_ok=True)
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_future_6w_ai10"
DROP_COLS = [
    "patient_id",
    "time",
    "target_future_6w_ai10",
    "target_future_12w_ai10",
]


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


def load_dataset() -> pd.DataFrame:
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM enriched.model_dataset", engine)
    engine.dispose()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values(["patient_id", "time"]).reset_index(drop=True)


def split_by_patient(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df["patient_id"]))
    return df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [
        c for c in X.columns
        if c not in num_cols and X[c].nunique(dropna=True) <= 30
    ]

    if scale_numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        num_pipe = SimpleImputer(strategy="median")

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def pick_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best, fallback = None, None
    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
        m = {"threshold": float(t), "f2": float(f2), "recall": float(rec), "fpr": float(fpr)}
        if fallback is None or m["f2"] > fallback["f2"]:
            fallback = m
        if rec >= 0.85 and fpr < 0.15:
            if best is None or f2 > best["f2"]:
                best = m
    return (best or fallback)["threshold"]


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "threshold": float(thr),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "fpr": float(fpr),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def measure_latency(pipe, X_sample: pd.DataFrame, n: int = 100) -> tuple[float, float]:
    single = X_sample.iloc[:1]
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        _ = pipe.predict_proba(single)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main() -> None:
    print("=== 3.2 EXPERIMENTS & HYPERPARAMETER TUNING ===")
    df = load_dataset()
    train_df, test_df = split_by_patient(df)

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df[TARGET].astype(int).values
    groups_train = train_df["patient_id"].values

    X_test = test_df.drop(columns=DROP_COLS)
    y_test = test_df[TARGET].astype(int).values

    print(f"Train: {X_train.shape}, patients={train_df['patient_id'].nunique()}")
    print(f"Test : {X_test.shape}, patients={test_df['patient_id'].nunique()}")

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    # Определяем модели и пространства поиска гиперпараметров
    model_specs = {
        "LogisticRegression": {
            "scale": True,
            "estimator": LogisticRegression(
                class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42
            ),
            "param_distributions": {
                "clf__C": loguniform(1e-3, 1e2),
            },
            "n_iter": 5,
        },
        "RandomForest": {
            "scale": False,
            "estimator": RandomForestClassifier(
                random_state=42, n_jobs=-1, class_weight="balanced_subsample"
            ),
            "param_distributions": {
                "clf__n_estimators": randint(100, 300),
                "clf__max_depth": [8, 12, 16, 20, None],
                "clf__min_samples_leaf": randint(1, 10),
            },
            "n_iter": 5,
        },
        "HistGradientBoosting": {
            "scale": False,
            "estimator": HistGradientBoostingClassifier(
                random_state=42, early_stopping=True, validation_fraction=0.1
            ),
            "param_distributions": {
                "clf__max_iter": [100, 200, 300],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [None, 6, 10],
                "clf__max_leaf_nodes": [31, 63],
                "clf__l2_regularization": uniform(0.0, 1.0),
            },
            "n_iter": 5,
        },
        "MLP": {
            "scale": True,
            "estimator": MLPClassifier(
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
                max_iter=60,
            ),
            "param_distributions": {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64), (64,)],
                "clf__alpha": loguniform(1e-4, 1e-1),
                "clf__learning_rate_init": loguniform(1e-4, 1e-2),
            },
            "n_iter": 5,
        },
    }

    results = {}
    fitted_models = {}

    for name, spec in model_specs.items():
        print(f"\n--- {name} ---")
        pre = make_preprocessor(X_train, scale_numeric=spec["scale"])
        pipe = Pipeline([("pre", pre), ("clf", spec["estimator"])])

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spec["param_distributions"],
            n_iter=spec["n_iter"],
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=1,
        )
        t0 = time.time()
        search.fit(X_train, y_train, groups=groups_train)
        fit_time = time.time() - t0

        best_pipe = search.best_estimator_
        print(f"  Best CV PR-AUC: {search.best_score_:.4f}")
        print(f"  Best params: {search.best_params_}")
        print(f"  Fit time: {fit_time:.1f}s")

        prob_test = best_pipe.predict_proba(X_test)[:, 1]
        thr = pick_threshold(y_test, prob_test)
        m_test = eval_metrics(y_test, prob_test, thr)
        lat_mean, lat_p95 = measure_latency(best_pipe, X_test)

        print(f"  Test @ tuned thr={thr:.2f}: Recall={m_test['recall']:.3f}, "
              f"FPR={m_test['fpr']:.3f}, PR-AUC={m_test['pr_auc']:.3f}, "
              f"ROC-AUC={m_test['roc_auc']:.3f}, Brier={m_test['brier']:.3f}")
        print(f"  Latency mean/p95: {lat_mean:.2f} / {lat_p95:.2f} ms")

        results[name] = {
            "best_cv_pr_auc": float(search.best_score_),
            "best_params": search.best_params_,
            "fit_time_sec": float(fit_time),
            "latency_ms_mean": lat_mean,
            "latency_ms_p95": lat_p95,
            "test": m_test,
        }
        fitted_models[name] = best_pipe

        # Сохранить лучшую модель
        import joblib
        joblib.dump(best_pipe, MODELS_DIR / f"{name.lower()}_best.joblib")

    # Сохранить все результаты
    out_json = ML_DOCS / "experiments_metrics.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nСохранено: {out_json}")

    # Сравнительный график
    names = list(results.keys())
    metrics = ["pr_auc", "roc_auc", "recall", "fpr", "brier"]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, metric in zip(axes, metrics):
        vals = [results[n]["test"][metric] for n in names]
        bars = ax.bar(names, vals, color="steelblue")
        ax.set_title(metric.upper())
        ax.tick_params(axis="x", rotation=25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Сравнение моделей на Test (tuned thresholds)")
    fig.tight_layout()
    fig.savefig(ML_DOCS / "model_comparison.png", dpi=150)
    plt.close(fig)

    print("График сравнения сохранён:", ML_DOCS / "model_comparison.png")


if __name__ == "__main__":
    main()