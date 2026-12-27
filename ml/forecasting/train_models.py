"""Train team models on identical explicit features; choose using validation only."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from ml.forecasting.features import ROOT, FEATURES, TARGET, SCHEMA_VERSION
from ml.forecasting.preprocessing import prepare_data


def bounded_predictions(model, frame):
    values = frame.previous_available_beds.to_numpy() if model is None else model.predict(frame[FEATURES])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite model output.")
    return np.clip(np.rint(values), 0, frame.total_beds.to_numpy()).astype(int)


def metrics(frame, values):
    y = frame[TARGET]
    return {"MAE": float(mean_absolute_error(y, values)),
            "RMSE": float(np.sqrt(mean_squared_error(y, values))),
            "R2": float(r2_score(y, values))}


def fit_candidates(splits, *, trees=200, xgb_trees=300, jobs=2):
    train, val, test = splits
    models = {"persistence": None,
              "random_forest": RandomForestRegressor(n_estimators=trees, max_depth=15, random_state=42, n_jobs=jobs),
              "xgboost": XGBRegressor(n_estimators=xgb_trees, max_depth=6, learning_rate=.05,
                  subsample=.8, colsample_bytree=.8, objective="reg:squarederror", random_state=42, n_jobs=jobs, tree_method="hist")}
    for name, model in models.items():
        if model is not None:
            print(f"Training {name}...", flush=True)
            model.fit(train[FEATURES], train[TARGET])
    validation = {name: metrics(val, bounded_predictions(model, val)) for name, model in models.items()}
    # Select before inspecting the test metrics. Persistence is an eligible baseline.
    selected = min(validation, key=lambda name: (validation[name]["MAE"], validation[name]["RMSE"]))
    results = [{"model": name, "split": "validation", **m} for name, m in validation.items()]
    for name, model in models.items():
        results.append({"model": name, "split": "test", **metrics(test, bounded_predictions(model, test))})
    bundle = {"schema_version": SCHEMA_VERSION, "features": FEATURES, "selected_model": selected,
              "models": models, "trained_hospital_ids": sorted(map(int, train.hospital_id.unique())),
              "training_end": train.next_timestamp.max().isoformat(), "validation_end": val.next_timestamp.max().isoformat(),
              "test_end": test.next_timestamp.max().isoformat(), "simulation": True}
    return bundle, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    bundle, results = fit_candidates(prepare_data(), jobs=a.jobs)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    # New name intentionally rejects old artifacts with different feature schemas.
    model_path = ROOT / "models" / "forecasting_v2.joblib"
    temp = model_path.with_suffix(".tmp")
    joblib.dump(bundle, temp)
    temp.replace(model_path)
    pd.DataFrame(results).to_csv(ROOT / "reports" / "forecasting_comparison_v2.csv", index=False)
    summary = {k: v for k, v in bundle.items() if k != "models"}
    (ROOT / "reports" / "forecasting_selection_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).to_string(index=False))
    print("Selected on validation:", bundle["selected_model"])
    print("Saved:", model_path)


if __name__ == "__main__":
    main()
