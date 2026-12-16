"""
src/data/eda.py
===============
EDA для RAMIC-I: структура, пропуски, числовые/категориальные признаки,
корреляции, выбросы и баланс целевой переменной.

Запуск из корня проекта:
    python src/data/eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # без GUI, чтобы не зависало в терминале
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(BASE_DIR))

from src.data.load_data import load_ramic, merge_resp_async

DOCS_DIR = BASE_DIR / "docs"
EDA_DIR = DOCS_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = DOCS_DIR / "eda_summary.txt"

# Открываем файл для дублирования вывода
report_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    report_lines.append(str(msg))


def section(title: str) -> None:
    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


def main() -> None:
    sns.set_theme(style="whitegrid")

    # ------------------------------------------------------------------
    # 1. Загрузка
    # ------------------------------------------------------------------
    section("1. ЗАГРУЗКА ДАННЫХ")
    data = load_ramic(verbose=False)
    resp = data["respiratory"]
    async_df = data["asynchrony"]
    daily = data["daily_clinical"]
    demo = data["demographic"]
    anal = data["analytical"]

    merged = merge_resp_async(resp, async_df, how="inner")
    log(f"respiratory:    {resp.shape}")
    log(f"asynchrony:     {async_df.shape}")
    log(f"daily_clinical: {daily.shape}")
    log(f"demographic:    {demo.shape}")
    log(f"analytical:     {anal.shape}")
    log(f"merged resp+async: {merged.shape}")
    log(f"Уникальных пациентов: {merged['patient_id'].nunique()}")
    log(f"Диапазон времени: {merged['time'].min()} — {merged['time'].max()}")

    # ------------------------------------------------------------------
    # 2. Структура и dtypes
    # ------------------------------------------------------------------
    section("2. СТРУКТУРА MERGED (колонки и типы)")
    dtypes_df = pd.DataFrame({
        "dtype": merged.dtypes.astype(str),
        "non_null": merged.notna().sum(),
        "missing": merged.isna().sum(),
        "missing_pct": (merged.isna().mean() * 100).round(2),
    })
    log(dtypes_df.to_string())

    # ------------------------------------------------------------------
    # 3. Пропуски
    # ------------------------------------------------------------------
    section("3. АНАЛИЗ ПРОПУСКОВ (top-20 по missing_pct)")
    miss = (merged.isna().mean() * 100).sort_values(ascending=False)
    log(miss.head(20).round(2).to_string())

    # Топ-15 пропусков — barh
    fig, ax = plt.subplots(figsize=(10, 5))
    miss.head(15).sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Доля пропусков по признакам (%) — top-15")
    ax.set_xlabel("Missing, %")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "01_missing_top15.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Числовые признаки — describe
    # ------------------------------------------------------------------
    section("4. ЧИСЛОВЫЕ ПРИЗНАКИ — DESCRIBE")
    num_cols = [
        "peak_press", "mean_press", "stress_index", "peak_flow",
        "resp_rate", "resistance", "compliance", "tidal_volume",
        "sp02", "mean_art_press", "insp_time", "exp_time",
        "peak_exp_flow", "heart_rate", "plat_press", "peep",
        "breaths", "AI", "dt_breath", "ie_breath", "rt_breath",
        "sc_breath", "pc_breath",
    ]
    num_cols = [c for c in num_cols if c in merged.columns]
    desc = merged[num_cols].describe().T
    desc["missing_pct"] = (merged[num_cols].isna().mean() * 100).round(2)
    log(desc.round(2).to_string())

    # ------------------------------------------------------------------
    # 5. Категориальные признаки
    # ------------------------------------------------------------------
    section("5. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ")
    if "vm_mode" in merged.columns:
        log("\nvm_mode (10-мин окна):")
        vm_counts = merged["vm_mode"].value_counts(dropna=False)
        log(vm_counts.to_string())
        log((vm_counts / len(merged) * 100).round(2).to_string())

        fig, ax = plt.subplots(figsize=(8, 4))
        vm_counts.plot(kind="bar", ax=ax, color="teal")
        ax.set_title("Распределение режимов ИВЛ (vm_mode)")
        ax.set_ylabel("Количество окон")
        fig.tight_layout()
        fig.savefig(EDA_DIR / "02_vm_mode.png", dpi=150)
        plt.close(fig)

    if not demo.empty:
        log("\nДемография (demo):")
        for c in ["gender", "age_range", "admission_category",
                  "reason_for_mv", "icu_mortality", "hospital_mortality"]:
            if c in demo.columns:
                log(f"\n{demo[c].value_counts(dropna=False).head(10).to_string()}")

    if not daily.empty:
        log("\nDaily clinical — delirium / nmba:")
        for c in ["delirium", "nmba"]:
            if c in daily.columns:
                log(f"\n{daily[c].value_counts(dropna=False).to_string()}")

    # ------------------------------------------------------------------
    # 6. Анализ выбросов (IQR + физиологические границы)
    # ------------------------------------------------------------------
    section("6. АНАЛИЗ ВЫБРОСОВ (IQR, 1.5*IQR)")
    outlier_rows = []
    for c in num_cols:
        s = merged[c].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        pct = n_out / len(s) * 100 if len(s) else 0
        outlier_rows.append({
            "feature": c, "q1": q1, "q3": q3, "iqr": iqr,
            "lower": lo, "upper": hi,
            "n_outliers": n_out, "pct_outliers": round(pct, 2),
        })
    out_df = pd.DataFrame(outlier_rows).sort_values("pct_outliers", ascending=False)
    log(out_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Корреляции (Spearman — устойчивее к выбросам)
    # ------------------------------------------------------------------
    section("7. КОРРЕЛЯЦИИ (Spearman, top по |r| с AI)")
    corr_cols = [c for c in num_cols if merged[c].notna().sum() > 1000]
    corr = merged[corr_cols].corr(method="spearman")
    if "AI" in corr.columns:
        ai_corr = corr["AI"].drop("AI").sort_values(key=lambda s: s.abs(), ascending=False)
        log("\nТоп-15 корреляций с AI (Spearman):")
        log(ai_corr.head(15).round(3).to_string())

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Корреляционная матрица (Spearman) числовых признаков")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 8. Целевая переменная: баланс классов
    # ------------------------------------------------------------------
    section("8. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ — БАЛАНС КЛАССОВ")
    ai = merged["AI"].astype(float)

    log("\nТекущий AI (Global Asynchrony Index):")
    log(ai.describe().round(3).to_string())

    for thr in [5, 10, 15, 20, 30]:
        pos = int((ai >= thr).sum())
        pct = pos / len(merged) * 100
        log(f"  AI >= {thr:>2}: {pos:>6} окон ({pct:5.2f}%)")

    # График распределения AI (лог-шкала)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ai.dropna(), bins=60, color="slateblue", alpha=0.85)
    ax.axvline(10, color="red", linestyle="--", label="AI = 10 (порог)")
    ax.set_title("Распределение AI (10-мин окна)")
    ax.set_xlabel("AI, %")
    ax.set_ylabel("Частота")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EDA_DIR / "04_ai_distribution.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 9. Кандидатные прогностические целевые переменные
    # ------------------------------------------------------------------
    section("9. КАНДИДАТНЫЕ ПРОГНОСТИЧЕСКИЕ ТАРГЕТЫ (по patient_id)")

    merged = merged.sort_values(["patient_id", "time"]).reset_index(drop=True)

    # Текущий флаг AI >= 10
    merged["target_current_ai10"] = (merged["AI"] >= 10).astype(int)

    # Будущие окна: для каждого пациента считаем, появится ли AI >= 10
    # в следующих k окнах (k=6 -> ~1 час; k=12 -> ~2 часа; k=24 -> ~4 часа)
    for k in [6, 12, 24]:
        future_max = (
            merged.groupby("patient_id")["AI"]
            .transform(lambda s: s.shift(-1).rolling(k, min_periods=1).max().shift(-(k - 1)))
        )
        # проще и надёжнее — обратный rolling по времени внутри пациента
        future_any = (
            merged.groupby("patient_id")["AI"]
            .transform(lambda s: s[::-1].rolling(k, min_periods=1).max()[::-1].shift(-1))
            >= 10
        ).astype(int)
        col = f"target_future_{k}w_ai10"
        merged[col] = future_any
        pct = future_any.mean() * 100
        log(f"  {col}: положительных {int(future_any.sum())} ({pct:.2f}%)")

    # Комбинированный риск: высокая асинхрония ИЛИ низкий SpO2 / высокий peak_press
    merged["current_risk_combo"] = (
        (merged["AI"] >= 10)
        | (merged["sp02"] < 90)
        | (merged["peak_press"] > 35)
    ).astype(int)
    log(
        f"\nТекущий комбинированный риск (AI>=10 | SpO2<90 | peak_press>35): "
        f"{int(merged['current_risk_combo'].sum())} "
        f"({merged['current_risk_combo'].mean() * 100:.2f}%)"
    )

    # Bar-чарт баланса классов
    targets = [
        ("target_current_ai10", "AI>=10 (текущий)"),
        ("target_future_6w_ai10", "AI>=10 в след. 1ч"),
        ("target_future_12w_ai10", "AI>=10 в след. 2ч"),
        ("target_future_24w_ai10", "AI>=10 в след. 4ч"),
        ("current_risk_combo", "Combo-риск (текущий)"),
    ]
    target_stats = []
    for col, label in targets:
        if col in merged.columns:
            pos = int(merged[col].sum())
            pct = merged[col].mean() * 100
            target_stats.append({"target": label, "positive_pct": pct, "n_pos": pos})
            log(f"  {label}: {pos} ({pct:.2f}%)")

    tstat_df = pd.DataFrame(target_stats)
    if not tstat_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(tstat_df["target"], tstat_df["positive_pct"], color="coral")
        ax.set_ylabel("Положительный класс, %")
        ax.set_title("Баланс классов по кандидатным целевым переменным")
        for bar, pct in zip(bars, tstat_df["positive_pct"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{pct:.1f}%", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(EDA_DIR / "05_target_balance.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 10. Сводка
    # ------------------------------------------------------------------
    section("10. ВЫВОДЫ EDA (кратко)")
    log("- merged resp+async: 100 459 окон, 155 пациентов, шаг 10 минут.")
    log("- Основные пропуски: stress_index (~72%), plat_press (~26%), "
        "mean_art_press (~18%), compliance/resistance (~16%).")
    log("- AI сильно скошен вправо: median=0, 75%=3.72, max=100.")
    log("- AI>=10: ~14.4% окон — клинически осмысленный порог асинхронии.")
    log("- Предлагаемая целевая переменная: future_ai10 (или combo) — "
        "бинарный риск ухудшения/рассогласования; выбор порога и горизонта "
        "фиксируется после сравнения кандидатов (см. раздел 9).")

    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nОтчёт сохранён: {REPORT_PATH}")
    print(f"Графики сохранены в: {EDA_DIR}")


if __name__ == "__main__":
    main()