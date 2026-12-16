"""
src/data/load_data.py
=====================
Единый загрузчик RAMIC-I (.tab) и Clarus v0.4 (.csv) с очисткой,
парсингом времени и физиологической фильтрацией.

Использование:
    from src.data.load_data import load_ramic, load_clarus, merge_resp_async
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Пути по умолчанию (относительно корня проекта)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RAMIC_DIR = BASE_DIR / "data" / "raw" / "ramic"
DEFAULT_CLARUS_DIR = BASE_DIR / "data" / "raw" / "clarus"
DEFAULT_PROCESSED_DIR = BASE_DIR / "data" / "processed"

# ---------------------------------------------------------------------------
# Допустимые физиологические диапазоны (из официального data_filtering.py)
# Формат: {колонка: [min, max]} — включительно.
# ---------------------------------------------------------------------------
ADMISSIBLE_RANGES: dict[str, list[float]] = {
    "peak_press":     [0,    80],
    "mean_press":     [0,    50],
    "stress_index":   [0.5,  1.5],
    "peak_flow":      [0,   150],
    "resp_rate":      [0,    60],
    "resistance":     [0,    50],
    "compliance":     [0,   150],
    "tidal_volume":   [0,  2000],
    "sp02":           [0,   100],
    "mean_art_press": [0,   200],
    "peak_exp_flow":  [-150,  0],
    "heart_rate":     [0,   300],
    "plat_press":     [0,    60],
    "peep":           [0,    50],
}

NULL_TOKENS = {"nan", "na", "n/a", "null", "none", "", " ", "not applicable"}


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def _detect_separator(path: Path) -> str:
    """Определить разделитель: ';' или '\\t' по первой строке файла."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    if ";" in header and header.count(";") >= header.count("\t"):
        return ";"
    return "\t"


def _clean_str(series: pd.Series) -> pd.Series:
    """Очистка строковых колонок: кавычки, пробелы, null-токены → np.nan."""
    s = series.astype(str).str.strip().str.strip('"').str.strip("'")
    return s.replace({
        "": np.nan, " ": np.nan,
        "nan": np.nan, "NaN": np.nan,
        "NULL": np.nan, "null": np.nan,
        "NA": np.nan, "N/A": np.nan, "n/a": np.nan,
        "not applicable": np.nan,
    })


def _to_numeric(series: pd.Series) -> pd.Series:
    """Конвертация в float с заменой десятичной запятой ('21,5' → 21.5)."""
    if series.dtype == object or str(series.dtype) in ("string", "str"):
        s = _clean_str(series)
        s = s.str.replace(",", ".", regex=False)
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def _clean_all_string_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Применить _clean_str ко всем строковым/object-колонкам."""
    for col in df.select_dtypes(include=["object", "string", "str"]).columns:
        df[col] = _clean_str(df[col])
    return df


def _read_ramic_file(path: Path) -> pd.DataFrame:
    """Прочитать .tab/.csv RAMIC с автоопределением разделителя и десятичной запятой."""
    sep = _detect_separator(path)
    df = pd.read_csv(
        path,
        sep=sep,
        decimal=",",
        na_values=["NaN", "nan", "NA", "NULL", "null", "", " ", "NaN23"],
        keep_default_na=True,
        low_memory=False,
    )
    df = _clean_all_string_cols(df)
    return df


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Привести имена колонок к единому виду (исправить опечатки и регистр)."""
    rename_map = {}
    cols_lower = {c.lower(): c for c in df.columns}

    if "hear_rate" in cols_lower and "heart_rate" not in cols_lower:
        rename_map[cols_lower["hear_rate"]] = "heart_rate"
    if "vmode1" in cols_lower and "vm_mode" not in cols_lower:
        rename_map[cols_lower["vmode1"]] = "vm_mode"
    if "apache_ii" in cols_lower and "apache_II" not in df.columns:
        rename_map[cols_lower["apache_ii"]] = "apache_II"

    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _parse_time(series: pd.Series) -> pd.Series:
    """Парсинг временных меток в UTC datetime."""
    return pd.to_datetime(series, utc=True, errors="coerce")


# ---------------------------------------------------------------------------
# Очистка отдельных таблиц
# ---------------------------------------------------------------------------
def clean_respiratory(
    df: pd.DataFrame,
    apply_plausibility_filter: bool = True,
    resp_time_offset_hours: float = 0.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Очистка respiratory: имена, время, числовые типы, фильтр выбросов."""
    df = _normalize_column_names(df.copy())
    df = _clean_all_string_cols(df)

    df["time"] = _parse_time(df["time"])
    if resp_time_offset_hours:
        df["time"] = df["time"] + pd.Timedelta(hours=resp_time_offset_hours)

    # Принудительно числовые колонки (с поддержкой запятой)
    num_cols = [c for c in ADMISSIBLE_RANGES if c in df.columns] + ["breaths", "insp_time", "exp_time"]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_numeric(df[c])

    removed = pd.Series(dtype="int64")
    if apply_plausibility_filter:
        removed_dict: dict[str, int] = {}
        for col, (lo, hi) in ADMISSIBLE_RANGES.items():
            if col in df.columns:
                mask = (df[col] < lo) | (df[col] > hi)
                n = int(mask.sum())
                if n > 0:
                    removed_dict[col] = n
                    df.loc[mask, col] = pd.NA
        removed = pd.Series(removed_dict, dtype="int64").sort_values(ascending=False)

    # vm_mode: привести к строковому category
    if "vm_mode" in df.columns:
        df["vm_mode"] = df["vm_mode"].astype("string").str.upper()

    df = df.dropna(subset=["patient_id", "time"]).sort_values(["patient_id", "time"])
    return df.reset_index(drop=True), removed


def clean_asynchrony(
    df: pd.DataFrame,
    resp_time_offset_hours: float = 0.0,
) -> pd.DataFrame:
    """Очистка asynchrony."""
    df = _normalize_column_names(df.copy())
    df = _clean_all_string_cols(df)

    df["time"] = _parse_time(df["time"])
    if resp_time_offset_hours:
        df["time"] = df["time"] + pd.Timedelta(hours=resp_time_offset_hours)

    num_cols = [
        "DT", "IE", "RT", "RTBS", "SC", "PC", "breaths",
        "dt_breath", "ie_breath", "rt_breath", "rtbs_breath",
        "sc_breath", "pc_breath", "AI",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_numeric(df[c])

    df = df.dropna(subset=["patient_id", "time"]).sort_values(["patient_id", "time"])
    return df.reset_index(drop=True)


def clean_daily_clinical(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка daily clinical: NaN23, типы, RASS>4, delirium, дата без времени."""
    df = _normalize_column_names(df.copy())
    df = _clean_all_string_cols(df)

    df["time"] = _parse_time(df["time"])

    # Аномалии из официального data_filtering.py
    df = df.replace({"NaN23": np.nan, "nan23": np.nan})

    if "cum_fluid_balance" in df.columns:
        df["cum_fluid_balance"] = _to_numeric(df["cum_fluid_balance"])
    if "rass_16h" in df.columns:
        df["rass_16h"] = _to_numeric(df["rass_16h"])
        df.loc[df["rass_16h"] > 4, "rass_16h"] = np.nan

    # delirium: yes/no -> 1/0, "not applicable" уже стал NaN
    if "delirium" in df.columns:
        d = df["delirium"].astype(str).str.lower().str.strip()
        df["delirium"] = d.map({"yes": 1.0, "no": 0.0})
        df["delirium"] = _to_numeric(df["delirium"])

    # Числовые клинические колонки
    num_cols = [
        "is_inv_vent", "vm_day", "ph", "paco2", "noradrenalin",
        "dopamine", "dobutamine", "midazolam", "propofol",
        "remifentanil", "clonidine", "dexmedetomidine",
        "morphine", "fentanil", "sofa_daily",
        "rass_8h", "rass_16h", "rass_24h",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_numeric(df[c])

    if "nmba" in df.columns:
        df["nmba"] = df["nmba"].astype("string").str.lower()

    df["date"] = df["time"].dt.floor("D")

    df = df.dropna(subset=["patient_id", "time"]).sort_values(["patient_id", "time"])
    return df.reset_index(drop=True)


def clean_demographic(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка demographic (в raw разделитель ';', числовые с запятой)."""
    df = _normalize_column_names(df.copy())
    df = _clean_all_string_cols(df)

    num_cols = [
        "apache_II", "sofa_at_admission", "icu_stay", "hospital_stay",
        "days_on_mv", "ventilator_free_days", "weight", "height",
        "icu_mortality", "hospital_mortality",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_numeric(df[c])

    return df.dropna(subset=["patient_id"]).reset_index(drop=True)


def clean_analytical(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка analytical (лабораторные данные)."""
    df = _normalize_column_names(df.copy())
    df = _clean_all_string_cols(df)

    if "time" in df.columns:
        df["time"] = _parse_time(df["time"])

    for c in df.columns:
        if c not in ("patient_id", "time"):
            df[c] = _to_numeric(df[c])

    if "time" in df.columns:
        df = df.dropna(subset=["patient_id", "time"]).sort_values(["patient_id", "time"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Основные загрузчики
# ---------------------------------------------------------------------------
def load_ramic(
    ramic_dir: str | Path = DEFAULT_RAMIC_DIR,
    apply_plausibility_filter: bool = True,
    resp_time_offset_hours: float = 0.0,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Загрузить и очистить все таблицы RAMIC-I."""
    ramic_dir = Path(ramic_dir)
    if verbose:
        print(f"[load_ramic] Директория: {ramic_dir}")

    def _find(prefix: str) -> Path:
        for ext in (".tab", ".csv"):
            p = ramic_dir / f"{prefix}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Не найден файл {prefix}.tab/.csv в {ramic_dir}")

    resp_raw = _read_ramic_file(_find("ramic_respiratorydata"))
    async_raw = _read_ramic_file(_find("ramic_asynchronydata"))
    daily_raw = _read_ramic_file(_find("ramic_dailyclinicaldata"))
    demo_raw = _read_ramic_file(_find("ramic_demographicdata"))
    anal_raw = _read_ramic_file(_find("ramic_analyticaldata"))

    resp, removed = clean_respiratory(
        resp_raw,
        apply_plausibility_filter=apply_plausibility_filter,
        resp_time_offset_hours=resp_time_offset_hours,
    )
    async_df = clean_asynchrony(async_raw, resp_time_offset_hours=resp_time_offset_hours)
    daily = clean_daily_clinical(daily_raw)
    demo = clean_demographic(demo_raw)
    anal = clean_analytical(anal_raw)

    if verbose:
        print(f"  respiratory:    {resp.shape} (пациентов: {resp['patient_id'].nunique()})")
        print(f"  asynchrony:     {async_df.shape}")
        print(f"  daily_clinical: {daily.shape}")
        print(f"  demographic:    {demo.shape} -> колонки: {list(demo.columns)}")
        print(f"  analytical:     {anal.shape}")
        if not removed.empty:
            print("  Удалено выбросов (→ NaN):")
            for col, n in removed.items():
                print(f"    {col}: {n}")

    return {
        "respiratory": resp,
        "asynchrony": async_df,
        "daily_clinical": daily,
        "demographic": demo,
        "analytical": anal,
    }


def load_clarus(clarus_dir: str | Path = DEFAULT_CLARUS_DIR) -> dict[str, pd.DataFrame]:
    """Загрузить train.csv и tester.csv из Clarus v0.4."""
    clarus_dir = Path(clarus_dir)
    out = {}
    for name in ("train", "tester"):
        p = clarus_dir / f"{name}.csv"
        if p.exists():
            out[name] = pd.read_csv(p)
        else:
            out[name] = pd.DataFrame()
    return out


def merge_resp_async(
    respiratory: pd.DataFrame,
    asynchrony: pd.DataFrame,
    how: str = "inner",
) -> pd.DataFrame:
    """Соединить respiratory и asynchrony по (patient_id, time)."""
    merged = respiratory.merge(
        asynchrony,
        on=["patient_id", "time"],
        how=how,
        suffixes=("_resp", "_async"),
    )
    return merged.sort_values(["patient_id", "time"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI-проверка
# ---------------------------------------------------------------------------
def _main() -> None:
    parser = argparse.ArgumentParser(description="Проверка загрузки RAMIC-I и Clarus.")
    parser.add_argument("--ramic_dir", default=str(DEFAULT_RAMIC_DIR))
    parser.add_argument("--clarus_dir", default=str(DEFAULT_CLARUS_DIR))
    parser.add_argument("--offset_hours", type=float, default=0.0)
    parser.add_argument("--no_filter", action="store_true")
    parser.add_argument("--save_processed", action="store_true")
    args = parser.parse_args()

    data = load_ramic(
        ramic_dir=args.ramic_dir,
        apply_plausibility_filter=not args.no_filter,
        resp_time_offset_hours=args.offset_hours,
    )
    resp = data["respiratory"]
    async_df = data["asynchrony"]

    merged = merge_resp_async(resp, async_df, how="inner")
    print("\n[JOIN] respiratory + asynchrony (inner):")
    print(f"  resp={len(resp)}, async={len(async_df)}, merged={len(merged)}")
    print(f"  не сматчилось resp: {len(resp) - len(merged)}")
    print(f"  не сматчилось async: {len(async_df) - len(merged)}")

    print("\n[AI] describe:")
    if "AI" in merged.columns:
        print(merged["AI"].describe())
        print("AI > 0  :", int((merged["AI"] > 0).sum()))
        print("AI > 5  :", int((merged["AI"] > 5).sum()))
        print("AI > 10 :", int((merged["AI"] > 10).sum()))
        print("AI > 20 :", int((merged["AI"] > 20).sum()))

    if args.save_processed:
        DEFAULT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DEFAULT_PROCESSED_DIR / "ramic_resp_async_merged.parquet"
        merged.to_parquet(out_path, index=False)
        print(f"\nСохранено: {out_path}")

    clarus = load_clarus(args.clarus_dir)
    print("\n[CLARUS]")
    for k, df in clarus.items():
        print(f"  {k}: {df.shape}")


if __name__ == "__main__":
    _main()