"""
src/models/final_model.py
=========================
Блок 3.3: выбор финальной модели (HistGradientBoosting), глубокая оценка,
анализ ошибок, проверка гипотез (permutation importance + ablation),
сохранение модели и метаданных для развертывания.

Запуск из корня проекта:
    python src/models/final_model.py
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import sys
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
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

# Лучшие гиперпараметры HGB из Блока 3.2
BEST_HGB_PARAMS = {
    "l2_regularization": 0.9922115592912175,
    "learning_rate": 0.03,
    "max_depth": 6,
    "max_iter": 200,
    "max_leaf_nodes": 31,
}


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


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [
        c for c in X.columns
        if c not in num_cols and X[c].nunique(dropna=True) <= 30
    ]
    num_pipe = SimpleImputer(strategy="median")
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def make_pipeline(X: pd.DataFrame) -> Pipeline:
    pre = make_preprocessor(X)
    clf = HistGradientBoostingClassifier(
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        **BEST_HGB_PARAMS,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "threshold": float(thr),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(fbeta_score(y_true, y_pred, beta=1, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def pick_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Подобрать пороги: best F2, Recall>=0.85, FPR<0.15."""
    best_f2, best_recall85, best_fpr15 = None, None, None
    for t in np.linspace(0.05, 0.95, 181):
        m = compute_metrics(y_true, y_prob, t)
        if best_f2 is None or m["f2"] > best_f2["f2"]:
            best_f2 = m
        if m["recall"] >= 0.85:
            if best_recall85 is None or m["fpr"] < best_recall85["fpr"]:
                best_recall85 = m
        if m["fpr"] < 0.15:
            if best_fpr15 is None or m["f2"] > best_fpr15["f2"]:
                best_fpr15 = m
    return {
        "best_f2": best_f2,
        "recall_ge_85": best_recall85,
        "fpr_lt_15": best_fpr15,
    }


def is_apparatus_col(col: str) -> bool:
    bases = {
        "DT", "IE", "RT", "RTBS", "SC", "PC", "AI",
        "dt_breath", "ie_breath", "rt_breath", "rtbs_breath",
        "sc_breath", "pc_breath",
        "peak_press", "mean_press", "stress_index", "peak_flow",
        "resp_rate", "resistance", "compliance", "tidal_volume",
        "insp_time", "exp_time", "peak_exp_flow", "plat_press",
        "peep", "breaths_resp", "breaths_async", "vm_mode",
    }
    if col in bases:
        return True
    for b in bases:
        if col.startswith(f"{b}_roll") or col.startswith(f"{b}_lag") or col.startswith(f"{b}_diff"):
            return True
    if col.startswith("mismatch_"):
        return True
    return False


def main() -> None:
    print("=== 3.3 FINAL MODEL & EVALUATION ===")
    df = load_dataset()
    train_df, test_df = split_by_patient(df, test_size=0.2, seed=42)

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df[TARGET].astype(int).values
    X_test = test_df.drop(columns=DROP_COLS)
    y_test = test_df[TARGET].astype(int).values

    # 1. Обучение финальной модели HGB
    print("\n1. Training final HistGradientBoosting...")
    pipe = make_pipeline(X_train)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"   Fit time: {fit_time:.2f}s")

    prob_test = pipe.predict_proba(X_test)[:, 1]

    # 2. Пороговый анализ
    thrs = pick_thresholds(y_test, prob_test)
    print("\n2. Threshold analysis:")
    for name, m in thrs.items():
        if m:
            print(f"   {name}: thr={m['threshold']:.3f}, Recall={m['recall']:.3f}, "
                  f"Precision={m['precision']:.3f}, FPR={m['fpr']:.3f}, F2={m['f2']:.3f}")

    # Основной рабочий порог — из условия FPR < 0.15 (максимизация F2)
    primary = thrs["fpr_lt_15"] or thrs["best_f2"]
    primary_thr = primary["threshold"]
    print(f"\n   Primary threshold (FPR<0.15 & best F2): {primary_thr:.3f}")

    # 3. Глубокая оценка (графики + метрики)
    print("\n3. Deep evaluation...")
    m_test = compute_metrics(y_test, prob_test, primary_thr)

    # ROC & PR
    fpr_arr, tpr_arr, _ = roc_curve(y_test, prob_test)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, prob_test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(fpr_arr, tpr_arr, label=f"ROC-AUC={m_test['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].axvline(m_test["fpr"], color="red", ls="--", alpha=0.6, label=f"FPR={m_test['fpr']:.3f}")
    axes[0].set_title("ROC — final HGB")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("Recall")
    axes[0].legend()

    axes[1].plot(rec_arr, prec_arr, label=f"PR-AUC={m_test['pr_auc']:.3f}")
    axes[1].axvline(m_test["recall"], color="red", ls="--", alpha=0.6,
                    label=f"Recall={m_test['recall']:.3f}")
    axes[1].set_title("Precision-Recall — final HGB")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ML_DOCS / "final_roc_pr.png", dpi=150)
    plt.close(fig)

    # Confusion matrix
    y_pred = (prob_test >= primary_thr).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["0", "1"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix @ thr={primary_thr:.2f}")
    fig.tight_layout()
    fig.savefig(ML_DOCS / "final_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Calibration
    prob_true, prob_pred = calibration_curve(y_test, prob_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=f"Brier={m_test['brier']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Calibration — final HGB")
    ax.set_xlabel("Mean predicted prob"); ax.set_ylabel("Fraction positives")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ML_DOCS / "final_calibration.png", dpi=150)
    plt.close(fig)

    # 4. Анализ ошибок
    print("\n4. Error analysis...")
    err_df = test_df[["patient_id", "time", TARGET]].copy()
    err_df["prob"] = prob_test
    err_df["pred"] = y_pred
    err_df["error_type"] = np.select(
        [(err_df[TARGET] == 1) & (err_df["pred"] == 0),
         (err_df[TARGET] == 0) & (err_df["pred"] == 1)],
        ["FN", "FP"], default="OK"
    )
    err_counts = err_df["error_type"].value_counts().to_dict()
    print("   Error counts:", err_counts)

    top_fp = err_df[err_df["error_type"] == "FP"].groupby("patient_id").size().sort_values(ascending=False).head(10).to_dict()
    top_fn = err_df[err_df["error_type"] == "FN"].groupby("patient_id").size().sort_values(ascending=False).head(10).to_dict()
    print("   Top FP patients:", top_fp)
    print("   Top FN patients:", top_fn)

    # 5. Permutation importance (на подвыборке test для скорости)
    print("\n5. Permutation importance...")
    sample_idx = np.random.RandomState(42).choice(len(X_test), size=min(1500, len(X_test)), replace=False)
    X_perm = X_test.iloc[sample_idx]
    y_perm = y_test[sample_idx]
    perm = permutation_importance(
        pipe, X_perm, y_perm,
        scoring="average_precision",
        n_repeats=3, random_state=42, n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": X_perm.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    print("   Top-15 features (permutation, PR-AUC drop):")
    print(imp_df.head(15).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 6))
    top20 = imp_df.head(20).iloc[::-1]
    ax.barh(top20["feature"], top20["importance_mean"], xerr=top20["importance_std"], color="teal")
    ax.set_title("Permutation importance (PR-AUC drop) — top-20")
    ax.set_xlabel("Δ PR-AUC")
    fig.tight_layout()
    fig.savefig(ML_DOCS / "final_permutation_importance.png", dpi=150)
    plt.close(fig)

    # 6. Ablation study (H3): удаление аппаратных признаков
    print("\n6. Ablation study (H3: drop apparatus features)...")
    apparatus_cols = [c for c in X_train.columns if is_apparatus_col(c)]
    print(f"   Apparatus cols: {len(apparatus_cols)} / {X_train.shape[1]}")
    X_train_no_app = X_train.drop(columns=apparatus_cols)
    X_test_no_app = X_test.drop(columns=apparatus_cols)

    pipe_no_app = make_pipeline(X_train_no_app)
    pipe_no_app.fit(X_train_no_app, y_train)
    prob_no_app = pipe_no_app.predict_proba(X_test_no_app)[:, 1]
    thr_no_app = pick_thresholds(y_test, prob_no_app)["fpr_lt_15"] or pick_thresholds(y_test, prob_no_app)["best_f2"]
    m_no_app = compute_metrics(y_test, prob_no_app, thr_no_app["threshold"])
    delta_recall = m_test["recall"] - m_no_app["recall"]
    delta_pr_auc = m_test["pr_auc"] - m_no_app["pr_auc"]
    print(f"   Full HGB:    Recall={m_test['recall']:.3f}, PR-AUC={m_test['pr_auc']:.3f}")
    print(f"   No-app HGB:  Recall={m_no_app['recall']:.3f}, PR-AUC={m_no_app['pr_auc']:.3f}")
    print(f"   Delta:       ΔRecall={delta_recall:.3f}, ΔPR-AUC={delta_pr_auc:.3f}")

    # 7. Latency
    single = X_test.iloc[:1]
    lat_times = []
    for _ in range(150):
        t1 = time.perf_counter()
        _ = pipe.predict_proba(single)
        lat_times.append((time.perf_counter() - t1) * 1000)
    lat_mean = float(np.mean(lat_times))
    lat_p95 = float(np.percentile(lat_times, 95))
    print(f"\n7. Latency: mean={lat_mean:.2f} ms, p95={lat_p95:.2f} ms (<50 ms: {lat_p95 < 50})")

    # 8. Сохранение финальной модели и метаданных
    print("\n8. Saving model & metadata...")
    model_path = MODELS_DIR / "final_histgradientboosting.joblib"
    joblib.dump(pipe, model_path)

    # Версии окружения
    pkgs = ["pandas", "numpy", "scikit-learn", "scipy", "joblib", "sqlalchemy", "psycopg2-binary", "matplotlib"]
    ver_lines = [f"python={sys.version.split()[0]} ({platform.platform()})"]
    for p in pkgs:
        try:
            ver_lines.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError:
            ver_lines.append(f"{p}=NOT_INSTALLED")
    (MODELS_DIR / "requirements_versions.txt").write_text("\n".join(ver_lines), encoding="utf-8")

    metadata = {
        "model_name": "HistGradientBoostingClassifier",
        "model_path": str(model_path.name),
        "target": TARGET,
        "best_params": BEST_HGB_PARAMS,
        "fit_time_sec": fit_time,
        "latency_ms_mean": lat_mean,
        "latency_ms_p95": lat_p95,
        "thresholds": {
            "primary_fpr_lt_15": primary,
            "recall_ge_85": thrs["recall_ge_85"],
            "best_f2": thrs["best_f2"],
        },
        "test_metrics_at_primary": m_test,
        "ablation_no_apparatus": {
            "n_apparatus_cols": len(apparatus_cols),
            "metrics": m_no_app,
            "delta_recall": float(delta_recall),
            "delta_pr_auc": float(delta_pr_auc),
        },
        "error_counts": err_counts,
        "top_fp_patients": top_fp,
        "top_fn_patients": top_fn,
        "top10_features_permutation": imp_df.head(10).to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"   Saved: {model_path}")
    print(f"   Saved: {MODELS_DIR / 'model_metadata.json'}")
    print(f"   Saved: {MODELS_DIR / 'requirements_versions.txt'}")


if __name__ == "__main__":
    main()