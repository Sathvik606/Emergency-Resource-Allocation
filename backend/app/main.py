import os
from datetime import datetime, timezone
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, String, Float, Integer, DateTime, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from contextlib import asynccontextmanager

url = os.getenv("DATABASE_URL", "sqlite:///./emergency_demo.db")
engine = create_engine(
    url,
    **(
        {"connect_args": {"check_same_thread": False}}
        if url.startswith("sqlite")
        else {}
    ),
)


class Base(DeclarativeBase):
    pass


class Hospital(Base):
    __tablename__ = "hospitals"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    available_beds: Mapped[int] = mapped_column(Integer)


class Ambulance(Base):
    __tablename__ = "ambulances"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(30), default="available")


class Emergency(Base):
    __tablename__ = "emergencies"
    id: Mapped[int] = mapped_column(primary_key=True)
    description: Mapped[str] = mapped_column(String(1000))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(30), default="pending_review")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class Location(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class EmergencyIn(Location):
    description: str = Field(min_length=3, max_length=1000)


class HospitalIn(Location):
    name: str = Field(min_length=1, max_length=200)
    available_beds: int = Field(ge=0)


class AmbulanceIn(Location):
    name: str = Field(min_length=1, max_length=100)
    status: Literal["available", "busy", "offline"] = "available"


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="Emergency Resource Allocation — Simulation", lifespan=lifespan)


def serialize(row):
    return {c.name: getattr(row, c.name) for c in row.__table__.columns} | {
        "simulation": True
    }


def create(model, data):
    with Session(engine) as s:
        row = model(**data.model_dump())
        s.add(row)
        s.commit()
        s.refresh(row)
        return serialize(row)


def all_rows(model):
    with Session(engine) as s:
        return [serialize(r) for r in s.scalars(select(model).order_by(model.id))]


@app.get("/health")
def health():
    return {"status": "ok", "simulation": True}


@app.post("/emergencies", status_code=201)
def add_emergency(data: EmergencyIn):
    return create(Emergency, data)


@app.get("/emergencies")
def emergencies():
    return all_rows(Emergency)


@app.get("/emergencies/{id}")
def emergency(id: int):
    with Session(engine) as s:
        row = s.get(Emergency, id)
        if not row:
            raise HTTPException(404, "Emergency not found")
        return serialize(row)


@app.post("/hospitals", status_code=201)
def add_hospital(data: HospitalIn):
    return create(Hospital, data)


@app.get("/hospitals")
def hospitals():
    return all_rows(Hospital)


@app.post("/ambulances", status_code=201)
def add_ambulance(data: AmbulanceIn):
    return create(Ambulance, data)


@app.get("/ambulances")
def ambulances():
    return all_rows(Ambulance)


from backend.app.nlp import router as nlp_router

app.include_router(nlp_router)