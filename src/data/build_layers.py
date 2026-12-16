"""
src/data/build_layers.py
========================
Построение слоёв Cleaned, Features и Enriched в PostgreSQL на основе Raw Layer.

Запуск из корня проекта:
    python src/data/build_layers.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(BASE_DIR))

from src.data.load_data import (
    clean_respiratory,
    clean_asynchrony,
    clean_daily_clinical,
    clean_demographic,
    clean_analytical,
)

load_dotenv(BASE_DIR / ".env")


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


def read_raw(engine, table: str) -> pd.DataFrame:
    return pd.read_sql(f'SELECT * FROM raw."{table}"', engine)


def write_table(engine, df: pd.DataFrame, schema: str, table: str) -> None:
    df.to_sql(table, engine, schema=schema, if_exists="replace", index=False, chunksize=5000)
    print(f"  [OK] {schema}.{table}: {len(df)} rows, {len(df.columns)} cols")


def main() -> None:
    engine = get_engine()

    # ==================================================================
    # 1. CLEANED LAYER
    # ==================================================================
    print("\n=== 1. CLEANED LAYER ===")

    # Respiratory
    resp_raw = read_raw(engine, "respiratory")
    resp, removed = clean_respiratory(resp_raw, apply_plausibility_filter=True)
    write_table(engine, resp, "cleaned", "respiratory")
    if not removed.empty:
        print("  removed outliers:", removed.to_dict())

    # Asynchrony
    async_raw = read_raw(engine, "asynchrony").rename(columns={
        "dt": "DT", "ie": "IE", "rt": "RT", "rtbs": "RTBS",
        "sc": "SC", "pc": "PC", "ai": "AI",
    })
    async_df = clean_asynchrony(async_raw)
    write_table(engine, async_df, "cleaned", "asynchrony")

    # Daily clinical
    daily_raw = read_raw(engine, "daily_clinical")
    daily = clean_daily_clinical(daily_raw)
    write_table(engine, daily, "cleaned", "daily_clinical")

    # Demographic
    demo_raw = read_raw(engine, "demographic").rename(columns={"apache_ii": "apache_II"})
    demo = clean_demographic(demo_raw)
    write_table(engine, demo, "cleaned", "demographic")

    print("  Demographic non-null counts:")
    for c in demo.columns:
        if c != "patient_id":
            print(f"    {c}: {demo[c].notna().sum()}")

    # Analytical
    anal_raw = read_raw(engine, "analytical")
    anal = clean_analytical(anal_raw)
    write_table(engine, anal, "cleaned", "analytical")

    # ==================================================================
    # 2. FEATURES LAYER
    # ==================================================================
    print("\n=== 2. FEATURES LAYER ===")

    # Merge respiratory + asynchrony
    base = resp.merge(
        async_df, on=["patient_id", "time"], how="inner",
        suffixes=("_resp", "_async"),
    )
    print(f"  base merged: {base.shape}")
    base["date"] = base["time"].dt.floor("D")

    # --- Daily clinical join ---
    daily_feat = daily.copy()
    daily_feat["date"] = daily_feat["time"].dt.floor("D")
    daily_cols = [
        "ph", "paco2", "sofa_daily", "noradrenalin", "propofol",
        "midazolam", "remifentanil", "rass_8h", "rass_16h", "rass_24h",
        "cum_fluid_balance", "delirium", "nmba", "is_inv_vent", "vm_day",
    ]
    daily_cols = [c for c in daily_cols if c in daily_feat.columns]
    daily_feat = daily_feat[["patient_id", "date"] + daily_cols].drop_duplicates(["patient_id", "date"])
    daily_feat = daily_feat.rename(columns={c: f"daily_{c}" for c in daily_cols})
    base = base.merge(daily_feat, on=["patient_id", "date"], how="left")

    # --- Demographic join (only numeric with non-null) ---
    demo_feat = demo.copy()
    demo_num_cols = [
        c for c in demo_feat.columns
        if c != "patient_id"
        and pd.api.types.is_numeric_dtype(demo_feat[c])
        and demo_feat[c].notna().sum() > 0
    ]
    demo_feat = demo_feat[["patient_id"] + demo_num_cols].drop_duplicates("patient_id")
    demo_feat = demo_feat.rename(columns={c: f"demo_{c}" for c in demo_num_cols})
    base = base.merge(demo_feat, on="patient_id", how="left")

    # --- Analytical daily aggregates ---
    anal_feat = anal.copy()
    anal_feat["date"] = anal_feat["time"].dt.floor("D")
    anal_num_cols = [
        c for c in anal_feat.columns
        if c not in ["patient_id", "time", "date"]
        and pd.api.types.is_numeric_dtype(anal_feat[c])
    ]
    anal_daily = anal_feat.groupby(["patient_id", "date"])[anal_num_cols].mean().reset_index()
    anal_daily = anal_daily.rename(columns={c: f"lab_{c}" for c in anal_num_cols})
    base = base.merge(anal_daily, on=["patient_id", "date"], how="left")

    # --- Missing indicators ---
    for c in ["stress_index", "plat_press", "mean_art_press", "compliance", "resistance"]:
        if c in base.columns:
            base[f"is_missing_{c}"] = base[c].isna().astype(int)

    base = base.sort_values(["patient_id", "time"]).reset_index(drop=True)

    # --- Rolling features (per patient, time-based) ---
    print("  computing rolling features...")
    key_cols = [
        "peak_press", "mean_press", "compliance", "resistance",
        "sp02", "heart_rate", "tidal_volume", "resp_rate",
        "AI", "dt_breath", "ie_breath", "rt_breath", "sc_breath",
        "plat_press", "peep", "stress_index",
    ]
    key_cols = [c for c in key_cols if c in base.columns]

    parts = []
    for _, g in base.groupby("patient_id", sort=False):
        g = g.sort_values("time").set_index("time")
        for w in ["1h", "6h"]:
            for agg in ["mean", "std"]:
                rolled = g[key_cols].rolling(w, min_periods=1).agg(agg)
                for c in key_cols:
                    g[f"{c}_roll{w}_{agg}"] = rolled[c]
        for c in ["AI", "compliance", "peak_press"]:
            if c in g.columns:
                g[f"{c}_roll24h_mean"] = g[c].rolling("24h", min_periods=1).mean()
        g = g.reset_index()
        parts.append(g)
    base = pd.concat(parts, ignore_index=True)

    # --- Lag / diff features ---
    for c in ["AI", "peak_press", "compliance", "sp02", "heart_rate"]:
        if c in base.columns:
            base[f"{c}_lag1"] = base.groupby("patient_id")[c].shift(1)
            base[f"{c}_lag6"] = base.groupby("patient_id")[c].shift(6)
            base[f"{c}_diff1"] = base[c] - base[f"{c}_lag1"]

    # --- Mismatch features ---
    apparatus_risk = (
        (base["stress_index"] > 1.1)
        | (base["peak_press"] > 30)
        | (base["plat_press"] > 25)
        | (base["compliance"] < 30)
    ).astype(int)
    patient_comp = (
        (base["sp02"] >= 92)
        & (base["mean_art_press"] >= 65)
        & (base["heart_rate"].between(50, 120))
    ).astype(int)
    base["mismatch_binary"] = (apparatus_risk & patient_comp).astype(int)
    base["mismatch_pressure_spo2"] = base["peak_press"] / base["sp02"].replace(0, np.nan)
    base["mismatch_stress_spo2"] = base["stress_index"] * (100 - base["sp02"])

    # --- Targets ---
    print("  computing targets...")
    target_parts = []
    for _, g in base.groupby("patient_id", sort=False):
        g = g.sort_values("time")
        s_ai = g["AI"]
        for horizon in [6, 12]:
            future_max = s_ai[::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)
            g[f"target_future_{horizon}w_ai10"] = (future_max >= 10).astype(int)
        target_parts.append(g)
    base = pd.concat(target_parts, ignore_index=True)

    base = base.drop(columns=["date"], errors="ignore")

    write_table(engine, base, "features", "ventilator_features")
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_features_patient_time "
            "ON features.ventilator_features (patient_id, time)"
        ))

    # ==================================================================
    # 3. ENRICHED LAYER
    # ==================================================================
    print("\n=== 3. ENRICHED LAYER ===")
    enriched = base.copy()
    keep_always = ["patient_id", "time", "target_future_6w_ai10", "target_future_12w_ai10"]
    candidate_cols = [c for c in enriched.columns if c not in keep_always]

    miss_pct = enriched[candidate_cols].isna().mean()
    drop_miss = miss_pct[miss_pct > 0.8].index.tolist()
    if drop_miss:
        print(f"  dropping {len(drop_miss)} columns with >80% missing")
    enriched = enriched.drop(columns=drop_miss)

    constant_cols = [
        c for c in enriched.columns
        if c not in keep_always and enriched[c].nunique(dropna=False) <= 1
    ]
    if constant_cols:
        print(f"  dropping {len(constant_cols)} constant columns")
    enriched = enriched.drop(columns=constant_cols)

    write_table(engine, enriched, "enriched", "model_dataset")
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_enriched_patient_time "
            "ON enriched.model_dataset (patient_id, time)"
        ))

    print("\nГотово: Cleaned, Features и Enriched слои построены.")
    engine.dispose()


if __name__ == "__main__":
    main()