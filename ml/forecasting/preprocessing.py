"""Generate chronological 70/15/15 splits with the shared feature contract."""
from ml.forecasting.features import ROOT, FEATURES, TARGET, history_path, load_history, make_features, chronological_splits


def prepare_data():
    splits = chronological_splits(make_features(load_history(history_path())))
    output = ROOT / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)
    for name, df in zip(("train", "validation", "test"), splits):
        df[["timestamp", "next_timestamp", *FEATURES, TARGET]].to_csv(output / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows, {df.next_timestamp.min()} to {df.next_timestamp.max()}")
    return splits


if __name__ == "__main__":
    prepare_data()
