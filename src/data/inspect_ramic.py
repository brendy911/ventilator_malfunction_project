from pathlib import Path
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

BASE_DIR = Path(__file__).resolve().parents[2]
RAMIC_DIR = BASE_DIR / "data" / "raw" / "ramic"
CLARUS_DIR = BASE_DIR / "data" / "raw" / "clarus"


def load_tab(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        decimal=",",
        na_values=["NaN", "nan", "NA", "", " "],
        keep_default_na=True,
        low_memory=False,
    )
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.strip('"')
        df[col] = df[col].replace({"nan": np.nan, "NaN": np.nan, "": np.nan})
    return df


def inspect_ramic():
    print("=" * 100)
    print("RAMIC INSPECTION")
    print("Directory:", RAMIC_DIR)
    print("Files:", [p.name for p in sorted(RAMIC_DIR.glob("*.tab"))])

    dfs = {}
    for path in sorted(RAMIC_DIR.glob("*.tab")):
        name = path.name
        df = load_tab(path)
        dfs[name] = df

        print("\n" + "=" * 100)
        print(f"{name}: shape={df.shape}")
        print("columns:", list(df.columns))
        print("\nmissing top-10:")
        print(df.isna().sum().sort_values(ascending=False).head(10))

        if "patient_id" in df.columns:
            print("unique patient_id:", df["patient_id"].nunique())

        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
            print("time min/max:", df["time"].min(), "—", df["time"].max())

            diffs = []
            for _, g in df.groupby("patient_id"):
                t = g["time"].dropna().sort_values()
                if len(t) > 1:
                    diffs.append(t.diff().dropna())

            if diffs:
                all_d = pd.concat(diffs)
                print("time diff top-10:")
                print(all_d.value_counts().head(10))
                print("median time diff:", all_d.median())

        if "vm_mode" in df.columns:
            print("vm_mode values:")
            print(df["vm_mode"].value_counts(dropna=False).head(20))

        if "AI" in df.columns:
            print("AI describe:")
            print(df["AI"].describe())

        if "is_inv_vent" in df.columns:
            print("is_inv_vent:")
            print(df["is_inv_vent"].value_counts(dropna=False))

        if "vm_day" in df.columns:
            print("vm_day range:", df["vm_day"].min(), "—", df["vm_day"].max())

        print("duplicated rows:", df.duplicated().sum())

    # Пересечение patient_id
    print("\n" + "=" * 100)
    print("PATIENT ID OVERLAP")
    ids = {k: set(v["patient_id"].dropna().unique()) for k, v in dfs.items() if "patient_id" in v.columns}
    for k, s in ids.items():
        print(f"{k}: {len(s)} patients")
    if ids:
        common = set.intersection(*ids.values())
        print("common patients across all tables:", len(common))

    # Join respiratory + asynchrony
    resp_name = "ramic_respiratorydata.tab"
    async_name = "ramic_asynchronydata.tab"

    if resp_name in dfs and async_name in dfs:
        r = dfs[resp_name].copy()
        a = dfs[async_name].copy()
        r["time"] = pd.to_datetime(r["time"], utc=True, errors="coerce")
        a["time"] = pd.to_datetime(a["time"], utc=True, errors="coerce")

        key = ["patient_id", "time"]
        merged = r.merge(a, on=key, how="inner", suffixes=("_resp", "_async"))
        print("\n" + "=" * 100)
        print("JOIN RESPIRATORY + ASYNCHRONY")
        print("resp rows:", len(r), "async rows:", len(a), "inner join rows:", len(merged))
        print("resp rows not matched:", len(r) - len(merged))
        print("async rows not matched:", len(a) - len(merged))
    else:
        print("\n[WARN] respiratory or asynchrony file is missing in data/raw/ramic")


def inspect_clarus():
    print("\n" + "=" * 100)
    print("CLARUS INSPECTION")
    print("Directory:", CLARUS_DIR)
    for path in sorted(CLARUS_DIR.glob("*.csv")):
        df = pd.read_csv(path)
        print("\n" + "=" * 100)
        print(f"{path.name}: shape={df.shape}")
        print("columns:", list(df.columns))
        print(df.head(3))


if __name__ == "__main__":
    inspect_ramic()
    inspect_clarus()