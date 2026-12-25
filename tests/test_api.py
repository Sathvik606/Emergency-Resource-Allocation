import os

os.environ["DATABASE_URL"] = "sqlite:///./test_emergency.db"
from fastapi.testclient import TestClient
from backend.app.main import app, Base, engine


def test_workflow():
    Base.metadata.drop_all(engine)
    with TestClient(app) as c:
        assert c.app.title == "Emergency Resource Allocation — Simulation"
        assert c.get("/health").json()["simulation"]
        p = {"latitude": 16.5, "longitude": 80.6}
        assert (
            c.post(
                "/hospitals", json=p | {"name": "DEMO", "available_beds": 3}
            ).status_code
            == 201
        )
        assert c.post("/ambulances", json=p | {"name": "DEMO"}).status_code == 201
        r = c.post("/emergencies", json=p | {"description": "Synthetic test incident"})
        assert r.status_code == 201
        assert (
            c.get("/emergencies/" + str(r.json()["id"])).json()["status"]
            == "pending_review"
        )
        assert c.post("/emergencies", json=p | {"description": "x"}).status_code == 422
        assert c.get("/emergencies/999").status_code == 404
    Base.metadata.drop_all(engine)
