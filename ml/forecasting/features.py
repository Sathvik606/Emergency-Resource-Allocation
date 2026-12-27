"""Shared training/inference contract for one-hour synthetic bed forecasts."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["hospital_id", "total_beds", "previous_available_beds", "arrivals",
            "discharges", "available_beds_lag_24", "available_beds_lag_168",
            "target_hour", "target_day_of_week", "target_month"]
TARGET = "target_available_beds"
SCHEMA_VERSION = 2
RAW_COLUMNS = ["hospital_id", "timestamp", "total_beds", "arrivals", "discharges", "available_beds"]


def history_path(root=ROOT):
    for name in ("hospital_history.csv.gz", "hospital_history.csv"):
        path = root / "data" / name
        if path.is_file():
            return path
    raise FileNotFoundError("Place hospital_history.csv.gz or hospital_history.csv in data/.")


def load_history(path):
    df = pd.read_csv(path, usecols=RAW_COLUMNS + ["simulation"])
    if not df.simulation.astype(str).str.lower().eq("true").all():
        raise ValueError("Only explicitly synthetic history is supported.")
    df = df.drop(columns="simulation").drop_duplicates().copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    if df.timestamp.dt.tz is not None or df.timestamp.isna().any():
        raise ValueError("History must use a consistent timezone-naive simulation clock.")
    for col in set(RAW_COLUMNS) - {"timestamp"}:
        s = pd.to_numeric(df[col], errors="raise")
        if s.isna().any() or (s < 0).any() or (s % 1 != 0).any():
            raise ValueError(f"Invalid integer data: {col}")
        df[col] = s.astype("int64")
    if df.empty or (df.hospital_id < 1).any() or (df.total_beds < 1).any() or (df.available_beds > df.total_beds).any():
        raise ValueError("Invalid or empty hospital capacity history.")
    if not df.timestamp.eq(df.timestamp.dt.floor("h")).all():
        raise ValueError("Timestamps must fall on hourly boundaries.")
    df = df.sort_values(["hospital_id", "timestamp"]).reset_index(drop=True)
    if df.duplicated(["hospital_id", "timestamp"]).any():
        raise ValueError("Conflicting duplicate hospital timestamps.")
    gaps = df.groupby("hospital_id").timestamp.diff().dropna()
    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("History contains non-hourly gaps.")
    return df


def make_features(history):
    df = history.sort_values(["hospital_id", "timestamp"]).copy()
    group = df.groupby("hospital_id", sort=False)
    df["previous_available_beds"] = df.available_beds
    df["available_beds_lag_24"] = group.available_beds.shift(24)
    df["available_beds_lag_168"] = group.available_beds.shift(168)
    df["next_timestamp"] = df.timestamp + pd.Timedelta(hours=1)
    df["target_hour"] = df.next_timestamp.dt.hour
    df["target_day_of_week"] = df.next_timestamp.dt.dayofweek
    df["target_month"] = df.next_timestamp.dt.month
    # The target is created separately; it is never a model input.
    df[TARGET] = group.available_beds.shift(-1)
    return df.dropna(subset=FEATURES).copy()


def chronological_splits(features):
    df = features.dropna(subset=[TARGET]).copy()
    df = df[df[TARGET].between(0, df.total_beds)]
    times = sorted(df.next_timestamp.unique())
    a, b = int(len(times)*.70), int(len(times)*.85)
    if not 0 < a < b < len(times):
        raise ValueError("Not enough hourly history for chronological evaluation.")
    return tuple(df[df.next_timestamp.isin(t)].sort_values("next_timestamp") for t in
                 (times[:a], times[a:b], times[b:]))
