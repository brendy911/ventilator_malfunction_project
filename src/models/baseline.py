"""
src/models/baseline.py
======================
Baseline-модель (Logistic Regression) для задачи прогнозирования
скрытой неисправности/рассогласования «аппарат–пациент» (target_future_6w_ai10).

Запуск из корня проекта:
    python src/models/baseline.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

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
    df = pd.read_sql('SELECT * FROM enriched.model_dataset', engine)
    engine.dispose()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values(["patient_id", "time"]).reset_index(drop=True)
    return df


def split_by_patient(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Разбиение без утечки: все окна пациента попадают только в train или только в test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["patient_id"]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    return train_df, test_df


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [
        c for c in X.columns
        if c not in num_cols and X[c].nunique(dropna=True) <= 30
    ]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def pick_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Подобрать порог: max F2 при Recall >= 0.85 и FPR < 0.15; fallback — best F2."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best = None
    fallback = None
    for t in thresholds:
        m = evaluate(y_true, y_prob, t)
        if fallback is None or m["f2"] > fallback["f2"]:
            fallback = m
        if m["recall"] >= 0.85 and m["fpr"] < 0.15:
            if best is None or m["f2"] > best["f2"]:
                best = m
    return (best or fallback)["threshold"]


def main() -> None:
    print("=== 3.1 BASELINE (Logistic Regression) ===")
    df = load_dataset()
    print(f"Dataset: {df.shape}, patients={df['patient_id'].nunique()}")

    train_df, test_df = split_by_patient(df, test_size=0.2, seed=42)
    print(f"Train: {train_df.shape}, patients={train_df['patient_id'].nunique()}, pos={train_df[TARGET].mean():.4f}")
    print(f"Test : {test_df.shape}, patients={test_df['patient_id'].nunique()}, pos={test_df[TARGET].mean():.4f}")

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df[TARGET].astype(int).values
    X_test = test_df.drop(columns=DROP_COLS)
    y_test = test_df[TARGET].astype(int).values

    # Удалить строковые колонки с высокой кардинальностью (если вдруг есть)
    drop_high_card = [
        c for c in X_train.select_dtypes(include=["object", "string", "str"]).columns
        if X_train[c].nunique(dropna=True) > 30
    ]
    if drop_high_card:
        print("Dropping high-cardinality string columns:", drop_high_card)
        X_train = X_train.drop(columns=drop_high_card)
        X_test = X_test.drop(columns=drop_high_card)

    pre, num_cols, cat_cols = build_preprocessor(X_train)
    print(f"Features: {len(num_cols)} numeric + {len(cat_cols)} categorical -> {X_train.shape[1]} total")

    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        # n_jobs=-1,
        random_state=42,
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Fit time: {fit_time:.2f}s")

    # Предсказания на train/test
    prob_train = pipe.predict_proba(X_train)[:, 1]
    prob_test = pipe.predict_proba(X_test)[:, 1]

    # Порог 0.5 + подобранный порог
    m_test_05 = evaluate(y_test, prob_test, 0.5)
    thr = pick_threshold(y_test, prob_test)
    m_test_tuned = evaluate(y_test, prob_test, thr)
    m_train_tuned = evaluate(y_train, prob_train, thr)

    print("\n--- Test @ 0.5 ---")
    print(json.dumps(m_test_05, indent=2, ensure_ascii=False))
    print(f"\n--- Test @ tuned threshold {thr:.2f} ---")
    print(json.dumps(m_test_tuned, indent=2, ensure_ascii=False))
    print("\n--- Train @ tuned threshold ---")
    print(json.dumps(m_train_tuned, indent=2, ensure_ascii=False))

    # Замер latency на 1 окно (среднее по 200 запускам)
    sample = X_test.iloc[:1]
    times = []
    for _ in range(200):
        t1 = time.perf_counter()
        _ = pipe.predict_proba(sample)
        times.append((time.perf_counter() - t1) * 1000)
    latency_ms = float(np.mean(times))
    latency_p95 = float(np.percentile(times, 95))
    print(f"\nLatency: mean={latency_ms:.3f} ms, p95={latency_p95:.3f} ms (лимит < 50 ms)")

    # ------------------------------------------------------------------
    # Графики: ROC, PR, Confusion Matrix, Calibration
    # ------------------------------------------------------------------
    fpr_arr, tpr_arr, _ = roc_curve(y_test, prob_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, prob_test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(fpr_arr, tpr_arr, label=f"ROC-AUC = {m_test_tuned['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR (Recall)")
    axes[0].set_title("ROC curve — baseline")
    axes[0].legend()

    axes[1].plot(rec_arr, prec_arr, label=f"PR-AUC = {m_test_tuned['pr_auc']:.3f}")
    axes[1].axvline(0.85, color="red", linestyle="--", alpha=0.6, label="Recall=0.85")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve — baseline")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ML_DOCS / "baseline_roc_pr.png", dpi=150)
    plt.close(fig)

    # Confusion matrix
    y_pred = (prob_test >= thr).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["0", "1"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix @ thr={thr:.2f}")
    fig.tight_layout()
    fig.savefig(ML_DOCS / "baseline_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Calibration
    prob_true, prob_pred = calibration_curve(y_test, prob_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=f"Brier={m_test_tuned['brier']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve — baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ML_DOCS / "baseline_calibration.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Анализ ошибок: топ пациентов с FP/FN
    # ------------------------------------------------------------------
    err_df = test_df[["patient_id", "time", TARGET]].copy()
    err_df["prob"] = prob_test
    err_df["pred"] = y_pred
    err_df["error_type"] = np.select(
        [
            (err_df[TARGET] == 1) & (err_df["pred"] == 0),
            (err_df[TARGET] == 0) & (err_df["pred"] == 1),
        ],
        ["FN", "FP"],
        default="OK",
    )
    err_counts = err_df["error_type"].value_counts()
    print("\nError counts (test):")
    print(err_counts.to_string())

    fp_patients = (
        err_df[err_df["error_type"] == "FP"]
        .groupby("patient_id")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )
    fn_patients = (
        err_df[err_df["error_type"] == "FN"]
        .groupby("patient_id")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )
    print("\nTop FP patients:\n", fp_patients.to_string())
    print("\nTop FN patients:\n", fn_patients.to_string())

    # ------------------------------------------------------------------
    # Сохранить артефакты: метрики, отчёт, модель
    # ------------------------------------------------------------------
    metrics_all = {
        "baseline": "LogisticRegression(class_weight=balanced)",
        "target": TARGET,
        "split": "GroupShuffleSplit by patient_id (80/20)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_patients": int(train_df["patient_id"].nunique()),
        "test_patients": int(test_df["patient_id"].nunique()),
        "n_features_raw": int(X_train.shape[1]),
        "n_features_transformed": int(pipe.named_steps["pre"].transform(X_test.iloc[:1]).shape[1]),
        "fit_time_sec": float(fit_time),
        "latency_ms_mean": latency_ms,
        "latency_ms_p95": latency_p95,
        "test_at_0.5": m_test_05,
        "test_at_tuned": m_test_tuned,
        "train_at_tuned": m_train_tuned,
        "error_counts": err_counts.to_dict(),
        "top_fp_patients": fp_patients.to_dict(),
        "top_fn_patients": fn_patients.to_dict(),
    }
    (ML_DOCS / "baseline_metrics.json").write_text(
        json.dumps(metrics_all, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    model_path = MODELS_DIR / "baseline_logreg.joblib"
    joblib.dump(pipe, model_path)
    print(f"\nМодель сохранена: {model_path}")
    print(f"Метрики: {ML_DOCS / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()