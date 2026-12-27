"""Forecasting API uses SQLite IDs and existing CSV mapping; no resource mutation."""
import csv
import logging
from datetime import datetime
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from ml.forecasting.features import ROOT
from ml.forecasting.predict import forecast_dataset_hospital

router = APIRouter(prefix="/forecasting", tags=["Forecasting simulation"])
logger = logging.getLogger(__name__)


class ForecastInput(BaseModel):
    hospital_id: int = Field(gt=0, description="SQLite hospital primary key, not CSV hospital_id")
    as_of: datetime | None = Field(default=None, description="Exact hourly, timezone-naive historical simulation timestamp; omitted uses latest eligible observation")

    model: Literal["auto", "xgboost", "random_forest", "persistence"] = "auto"

    @field_validator("as_of")
    @classmethod
    def validate_as_of(cls, value):
        if value is not None and (value.tzinfo is not None or value.minute or value.second or value.microsecond):
            raise ValueError("Use a timezone-naive hourly simulation timestamp, e.g. 2026-03-01T12:00:00")
        return value


def get_hospital(hospital_id):
    # Local import avoids a circular import when main registers the router.
    from backend.app.main import engine, Hospital
    with Session(engine) as session:
        row = session.get(Hospital, hospital_id)
        return None if row is None else {"name": row.name, "available_beds": row.available_beds}


def resolve_dataset_id(db_id, name, *, root=None):
    root = ROOT if root is None else root
    path = root / "data" / "hospital_db_mapping.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    matches = [int(r["hospital_id"]) for r in rows if int(r["db_id"]) == db_id]
    if not matches:
        return None
    if len(matches) != 1 or sum(int(r["hospital_id"]) == matches[0] for r in rows) != 1:
        raise ValueError("Duplicate hospital mapping.")
    # Verify that the mapped external ID still corresponds to this database row.
    with (root / "data" / "hospitals.csv").open(encoding="utf-8", newline="") as file:
        source = [r for r in csv.DictReader(file) if int(r["hospital_id"]) == matches[0]]
    if len(source) != 1 or not name.startswith(f"[SIM OSM {source[0]['osm_id']}] "):
        raise ValueError("Stale hospital mapping; rebuild from your current database.")
    return matches[0]


@router.post("/predict")
def predict(body: ForecastInput):
    hospital = get_hospital(body.hospital_id)
    if hospital is None:
        raise HTTPException(404, "Hospital not found in database.")
    base = {"hospital_id": body.hospital_id, "simulation": True, "requires_review": True,
            "source": "synthetic_historical_replay", "database_available_beds": hospital["available_beds"],
            "notice": "Historical simulation only; not live or confirmed hospital capacity. No allocation or reservation is made."}
    try:
        dataset_id = resolve_dataset_id(body.hospital_id, hospital["name"])
        if dataset_id is None:
            return base | {"dataset_hospital_id": None, "status": "unavailable", "reason": "Hospital has no dataset mapping.", "predicted_available_beds": None}
        result = forecast_dataset_hospital(dataset_id, body.as_of, body.model)
        return base | {"dataset_hospital_id": dataset_id} | result
    except FileNotFoundError as exc:
        logger.warning("Forecasting file missing: %s", exc)
        raise HTTPException(503, "Forecasting data, mapping or trained model missing. See Task 10 setup instructions.") from exc
    except (ValueError, KeyError, TypeError, OSError) as exc:
        logger.exception("Forecasting input/artifact error")
        raise HTTPException(503, "Forecasting data or artifact invalid. Check mapping and retrain locally.") from exc
