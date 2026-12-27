"""Read-only synthetic history replay; never interprets a forecast as live capacity."""
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from ml.forecasting.features import ROOT, FEATURES, SCHEMA_VERSION, history_path, load_history, make_features


@lru_cache(maxsize=2)
def _history(path, modified_ns):
    return make_features(load_history(path))


@lru_cache(maxsize=2)
def _bundle(path, modified_ns):
    # Joblib deserialization is unsafe for untrusted files. Use locally trained artifacts only.
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION or bundle.get("features") != FEATURES or bundle.get("simulation") is not True or set(bundle.get("models", {})) != {"persistence", "random_forest", "xgboost"}:
        raise ValueError("Incompatible forecasting artifact. Retrain with train_models.")
    return bundle


def forecast_dataset_hospital(dataset_id, as_of=None, model_name="auto", *, root=ROOT):
    path = history_path(root)
    features = _history(path, path.stat().st_mtime_ns)
    rows = features[features.hospital_id.eq(dataset_id)]
    if as_of is not None:
        rows = rows[rows.timestamp.eq(pd.Timestamp(as_of))]
    if rows.empty:
        return {"status": "unavailable", "reason": "No eligible observation with 168 hours of history at requested time.", "predicted_available_beds": None}
    artifact = root / "models" / "forecasting_v2.joblib"
    if not artifact.is_file():
        raise FileNotFoundError("Run python -m ml.forecasting.train_models first.")
    bundle = _bundle(artifact, artifact.stat().st_mtime_ns)
    if dataset_id not in bundle["trained_hospital_ids"]:
        return {"status": "unavailable", "reason": "Hospital was not represented in model training.", "predicted_available_beds": None}
    row = rows.tail(1)
    selected = bundle["selected_model"]
    chosen = selected if model_name == "auto" else model_name
    model = bundle["models"][chosen]
    value = float(row.previous_available_beds.iloc[0] if model is None else model.predict(row[FEATURES])[0])
    if not np.isfinite(value):
        raise ValueError("Non-finite model output.")
    r = row.iloc[0]
    return {"status": "ok", "model": chosen, "validation_selected_model": selected, "as_of": r.timestamp.isoformat(),
            "forecast_for": r.next_timestamp.isoformat(), "horizon_minutes": 60,
            "observed_available_beds": int(r.previous_available_beds), "total_beds": int(r.total_beds),
            "predicted_available_beds": min(int(r.total_beds), max(0, round(value))),
            "evaluation_period": "training_or_validation" if r.next_timestamp <= pd.Timestamp(bundle["validation_end"]) else
                "held_out_test" if r.next_timestamp <= pd.Timestamp(bundle["test_end"]) else "beyond_recorded_test_period"}
