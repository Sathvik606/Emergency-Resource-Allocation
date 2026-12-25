
import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "hospital_history.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_data():

    print("Loading hospital history dataset...")

    df = pd.read_csv(INPUT_FILE)

    # 1. Remove exact duplicate records
    df = df.drop_duplicates()

    # 2. Convert timestamp
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    df = df.dropna(subset=["timestamp"])

    # 3. Sort by hospital and timestamp
    df = df.sort_values(
        ["hospital_id", "timestamp"]
    ).reset_index(drop=True)

    # 4. Check hourly continuity
    time_diff = df.groupby("hospital_id")["timestamp"].diff()

    invalid_gaps = time_diff.notna() & (
        time_diff != pd.Timedelta(hours=1)
    )

    print("Non-hourly gaps:", invalid_gaps.sum())

    if invalid_gaps.any():
        raise ValueError(
            "Irregular hourly records found. "
            "Inspect timestamp gaps before training."
        )

    # 5. Create historical features
    grouped = df.groupby("hospital_id")

    df["previous_available_beds"] = (
        grouped["available_beds"].shift(0)
    )

    df["available_beds_lag_24"] = (
        grouped["available_beds"].shift(24)
    )

    df["available_beds_lag_168"] = (
        grouped["available_beds"].shift(168)
    )

    # 6. Create next-hour target
    df["next_timestamp"] = grouped["timestamp"].shift(-1)

    df["target_available_beds"] = (
        grouped["available_beds"].shift(-1)
    )

    # Verify that next record is exactly one hour later
    valid_next_hour = (
        df["next_timestamp"] ==
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    df = df[valid_next_hour].copy()

    # 7. Create future calendar features
    df["target_hour"] = df["next_timestamp"].dt.hour
    df["target_day_of_week"] = (
        df["next_timestamp"].dt.dayofweek
    )
    df["target_month"] = df["next_timestamp"].dt.month

    # 8. Select model features
    feature_columns = [
        "hospital_id",
        "total_beds",
        "previous_available_beds",
        "arrivals",
        "discharges",
        "available_beds_lag_24",
        "available_beds_lag_168",
        "target_hour",
        "target_day_of_week",
        "target_month"
    ]

    target_column = "target_available_beds"

    # 9. Remove records without sufficient history
    df = df.dropna(
        subset=feature_columns + [target_column]
    ).copy()

    # 10. Check capacity constraints
    df = df[
        (df["target_available_beds"] >= 0) &
        (df["target_available_beds"] <= df["total_beds"])
    ].copy()

    # 11. Sort by target timestamp
    df = df.sort_values("next_timestamp").reset_index(
        drop=True
    )

    # 12. Chronological split: 70%, 15%, 15%
    unique_times = sorted(df["next_timestamp"].unique())

    train_end = int(len(unique_times) * 0.70)
    val_end = int(len(unique_times) * 0.85)

    train_cutoff = unique_times[train_end - 1]
    val_cutoff = unique_times[val_end - 1]

    train_df = df[
        df["next_timestamp"] <= train_cutoff
    ]

    val_df = df[
        (df["next_timestamp"] > train_cutoff) &
        (df["next_timestamp"] <= val_cutoff)
    ]

    test_df = df[
        df["next_timestamp"] > val_cutoff
    ]

    # 13. Save processed datasets
    train_df.to_csv(
        OUTPUT_DIR / "train.csv", index=False
    )

    val_df.to_csv(
        OUTPUT_DIR / "validation.csv", index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv", index=False
    )

    # 14. Display results
    print("\n========== PREPROCESSING RESULTS ==========")

    print("Total processed records:", len(df))
    print("Total features:", len(feature_columns))

    print("\nTraining records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Testing records:", len(test_df))

    print("\nTraining period:")
    print(train_df["next_timestamp"].min(),
          "to", train_df["next_timestamp"].max())

    print("\nValidation period:")
    print(val_df["next_timestamp"].min(),
          "to", val_df["next_timestamp"].max())

    print("\nTesting period:")
    print(test_df["next_timestamp"].min(),
          "to", test_df["next_timestamp"].max())

    print("\nFeature columns:")
    print(feature_columns)

    print("\nSaved files:")
    print(OUTPUT_DIR)

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    prepare_data()
