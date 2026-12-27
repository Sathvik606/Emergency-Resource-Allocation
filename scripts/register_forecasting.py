"""Register forecasting without replacing team-owned main.py."""
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "backend" / "app" / "main.py"
text = path.read_text(encoding="utf-8")
if "app.include_router(forecasting_router)" not in text:
    if "app = FastAPI(" not in text:
        raise SystemExit("Unexpected main.py; add the router manually.")
    text += "\n\nfrom backend.app.forecasting import router as forecasting_router\n\napp.include_router(forecasting_router)\n"
    path.write_text(text, encoding="utf-8")
    print("Forecasting router registered in main.py.")
else:
    print("Forecasting router already registered.")
