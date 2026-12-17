"""Unit-тесты для src/data/load_data.py."""

import numpy as np
import pandas as pd

from src.data.load_data import (
    ADMISSIBLE_RANGES,
    _clean_str,
    _normalize_column_names,
    _to_numeric,
    clean_respiratory,
    merge_resp_async,
)


def test_clean_str_replaces_null_tokens():
    s = pd.Series(["NaN", "nan", "NULL", "", " 42 ", '"7,5"', "not applicable"])
    out = _clean_str(s)
    assert out.isna().sum() == 5          # ← было 6
    assert out.iloc[4] == "42"


def test_to_numeric_handles_comma_decimal():
    s = pd.Series(["21,5", "0,25", "NaN", "7", None])
    out = _to_numeric(s)
    assert np.isclose(out.iloc[0], 21.5)
    assert np.isclose(out.iloc[1], 0.25)
    assert out.isna().sum() == 2          # ← было 3


def test_normalize_column_names_fixes_typos():
    df = pd.DataFrame(columns=["hear_rate", "vmode1", "apache_ii", "patient_id"])
    out = _normalize_column_names(df)
    assert "heart_rate" in out.columns
    assert "vm_mode" in out.columns
    assert "apache_II" in out.columns


def test_admissible_ranges_contains_key_features():
    for col in ["peak_press", "compliance", "sp02", "heart_rate", "stress_index"]:
        assert col in ADMISSIBLE_RANGES


def test_clean_respiratory_filters_outliers():
    df = pd.DataFrame({
        "patient_id": ["P1", "P1"],
        "time": ["2100-01-01 00:00", "2100-01-01 00:10"],
        "peak_press": [20.0, 200.0],   # 200 вне диапазона [0, 80]
        "sp02": [98.0, 50.0],
        "breaths": [20, 21],
        "vm_mode": ["vcv", "pcv"],
    })
    cleaned, removed = clean_respiratory(df, apply_plausibility_filter=True)
    assert cleaned.shape[0] == 2
    assert pd.isna(cleaned.loc[1, "peak_press"])
    assert "peak_press" in removed.index
    assert cleaned["vm_mode"].iloc[0] == "VCV"


def test_merge_resp_async_inner():
    resp = pd.DataFrame({
        "patient_id": ["P1", "P1"],
        "time": pd.to_datetime(["2100-01-01", "2100-01-02"], utc=True),
        "peak_press": [20, 25],
    })
    async_df = pd.DataFrame({
        "patient_id": ["P1"],
        "time": pd.to_datetime(["2100-01-01"], utc=True),
        "AI": [5.0],
    })
    merged = merge_resp_async(resp, async_df, how="inner")
    assert merged.shape[0] == 1
    assert "AI" in merged.columns