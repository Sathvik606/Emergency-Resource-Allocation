"""Isolated synthetic fixture; no production or local project DB writes."""
from datetime import datetime
import joblib
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.app import forecasting as api
from ml.forecasting.features import FEATURES, TARGET, load_history, make_features, chronological_splits
from ml.forecasting.predict import forecast_dataset_hospital, _bundle, _history
from ml.forecasting.train_models import fit_candidates


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("forecasting")
    (root / "data").mkdir()
    (root / "models").mkdir()
    rows = []
    for hospital in (1015, 1016):
        for i, timestamp in enumerate(pd.date_range("2026-01-01", periods=260, freq="h")):
            rows.append(dict(hospital_id=hospital, timestamp=timestamp, total_beds=20,
                arrivals=i%3, discharges=(i+1)%3, available_beds=10+i%4, simulation=True))
    path = root / "data" / "hospital_history.csv.gz"
    pd.DataFrame(rows).to_csv(path, index=False)
    features = make_features(load_history(path))
    splits = chronological_splits(features)
    bundle, results = fit_candidates(splits, trees=3, xgb_trees=3, jobs=1)
    joblib.dump(bundle, root / "models" / "forecasting_v2.joblib")
    (root / "data" / "hospital_db_mapping.csv").write_text("hospital_id,db_id\n1015,42\n", encoding="utf-8")
    (root / "data" / "hospitals.csv").write_text("hospital_id,osm_id\n1015,node/123\n", encoding="utf-8")
    yield root, features, splits, bundle, results
    _bundle.cache_clear()
    _history.cache_clear()


def test_temporal_split_and_features(fixture):
    _, features, (train, val, test), _, _ = fixture
    assert train.next_timestamp.max() < val.next_timestamp.min() < test.next_timestamp.min()
    assert TARGET not in FEATURES
    assert features.groupby("hospital_id").timestamp.min().eq(pd.Timestamp("2026-01-08")).all()
    assert features.groupby("hospital_id").tail(1)[TARGET].isna().all()


def test_selection_on_validation(fixture):
    _, _, _, bundle, results = fixture
    val = [r for r in results if r["split"] == "validation"]
    assert bundle["selected_model"] == min(val, key=lambda r: (r["MAE"], r["RMSE"]))["model"]
    assert {r["model"] for r in val} == {"persistence", "xgboost", "random_forest"}


def test_prediction_and_missing_history(fixture):
    root, *_ = fixture
    result = forecast_dataset_hospital(1015, root=root)
    assert result["status"] == "ok"
    assert 0 <= result["predicted_available_beds"] <= result["total_beds"]
    assert pd.Timestamp(result["forecast_for"]) - pd.Timestamp(result["as_of"]) == pd.Timedelta(hours=1)
    assert forecast_dataset_hospital(999, root=root)["status"] == "unavailable"
    assert forecast_dataset_hospital(1015, datetime(2026,1,1), root=root)["status"] == "unavailable"


def test_mapping_checks(fixture):
    root, *_ = fixture
    assert api.resolve_dataset_id(42, "[SIM OSM node/123] Example", root=root) == 1015
    assert api.resolve_dataset_id(43, "Sample", root=root) is None
    with pytest.raises(ValueError, match="Stale"):
        api.resolve_dataset_id(42, "[SIM OSM node/999] Other", root=root)


def test_api_contract(fixture, monkeypatch):
    root, *_ = fixture
    monkeypatch.setattr(api, "ROOT", root)
    monkeypatch.setattr(api, "get_hospital", lambda id: {"name": "[SIM OSM node/123] Example", "available_beds": 6} if id in (42, 43) else None)
    monkeypatch.setattr(api, "forecast_dataset_hospital", lambda id, as_of, model: forecast_dataset_hospital(id, as_of, model, root=root))
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        r = client.post("/forecasting/predict", json={"hospital_id": 42})
        assert r.status_code == 200, r.text
        assert r.json()["dataset_hospital_id"] == 1015
        assert r.json()["simulation"] and r.json()["requires_review"]
        assert r.json()["database_available_beds"] == 6
        for model in ("xgboost", "random_forest", "persistence"):
            selected = client.post("/forecasting/predict", json={"hospital_id": 42, "model": model})
            assert selected.status_code == 200
            assert selected.json()["model"] == model
        assert client.post("/forecasting/predict", json={"hospital_id": 42, "model": "invalid"}).status_code == 422
        assert client.post("/forecasting/predict", json={"hospital_id": 43}).json()["status"] == "unavailable"
        assert client.post("/forecasting/predict", json={"hospital_id": 999}).status_code == 404
        assert client.post("/forecasting/predict", json={"hospital_id": 0}).status_code == 422
        assert client.post("/forecasting/predict", json={"hospital_id": 42, "as_of": "2026-01-01T00:30:00"}).status_code == 422
        assert client.post("/forecasting/predict", json={"hospital_id": 42, "as_of": "2026-01-01T00:00:00Z"}).status_code == 422
        def missing(*args):
            raise FileNotFoundError("missing artifact")
        monkeypatch.setattr(api, "forecast_dataset_hospital", missing)
        assert client.post("/forecasting/predict", json={"hospital_id": 42}).status_code == 503
