# Emergency Resource Allocation – Phase 1
Local simulation only. No real patient information, no live dispatch, no clinical triage. No authentication yet; bind to localhost only.

Windows PowerShell (Python 3.11 or 3.12):
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```
Open http://127.0.0.1:8000/docs. In a second terminal run `.\.venv\Scripts\python.exe scripts/seed.py` once. Test with `.\.venv\Scripts\python.exe -m pytest -q` (separate test DB).

Optional PostgreSQL: install Docker Desktop, run `docker compose up -d`, then set `$env:DATABASE_URL = 'postgresql+psycopg://emergency:local_demo_only@localhost:5432/emergency'` before starting server. PostGIS image is provided; spatial columns/indexes and migrations are future work. Local default is SQLite.

This is a nationwide-capable simulation; the current sample seed data uses approximate city-center coordinates in Andhra Pradesh and is not a real facility dataset. Implemented: persistent hospital, ambulance, emergency creation and retrieval; input validation; sample resource seeding. Not implemented: geographic boundary checks, real hospital import, ML, route optimization, allocation, authentication, React, WebSockets. Do not use for real emergencies.
