# Task 10: forecasting API integration (review branch)

Based on `main` commit `8263d787d169f0a028faa4663694175ba568dae4` of Sathvik606/Emergency-Resource-Allocation. This package is a local review update, not a remote commit. No change to the original database schema, NLP endpoint, data-generation scripts, or old result reports. The five forecasting modules are updated; `features.py`, `train_models.py`, router, registration helper and tests are added. Original model algorithms and principal hyperparameters are retained, but retraining is required because the feature contract is corrected. The old model files are not used by this API.

## Apply from Windows PowerShell
1. Stop Uvicorn. Run `git status` and commit/stash your own changes before switching branches. Back up `emergency_demo.db`. From the repo root, run `git switch main`, `git pull --ff-only origin main`, `git switch -c feature/forecasting-integration`. If the branch already exists, inspect it first and use `git switch feature/forecasting-integration` instead. Do not overwrite other members' uncommitted changes.
2. Extract this ZIP directly into the project root (not an extra subfolder). It replaces the five existing `ml/forecasting` scripts and `requirements-forecasting.txt`; it does not replace `main.py`. Review changes with `git status` and `git diff`. Run `python scripts/register_forecasting.py` once to append the router registration safely. Inspect `main.py` afterward.
3. Activate `.venv`. Use Python 3.11 or 3.12. Install `python -m pip install -r requirements.txt -r requirements-forecasting.txt` and `python -m pip check`. Forecasting requirements now inherit the existing NLP requirements. If your NLP model was trained using a different scikit-learn version, retrain with `python -m scripts.train_nlp` under this environment. This can update NLP reports; review any changes separately.
4. Ensure `data/hospital_history.csv.gz` (or `hospital_history.csv`), `data/hospitals.csv`, and `data/hospital_db_mapping.csv` exist. The importer generates the mapping. If missing, back up your DB and run `python -m scripts.import_datasets` using the same absolute DATABASE_URL as the server. Do not import repeatedly just to test forecasts. If both compressed/uncompressed history files exist, the compressed original takes precedence. The data must use hourly timezone-naive simulation timestamps, not wall-clock time.
5. Train: `python -m ml.forecasting.train_models`. This automatically preprocesses the dataset into a chronological 70/15/15 split and trains RF and XGB against a persistence baseline; both models are saved locally in `models/forecasting_v2.joblib`, including the selected method and feature contract. Do not upload joblib artifacts or use artifacts from untrusted sources. `python -m ml.forecasting.compare_models` displays results. Old individual training entrypoints now run the unified comparison (run only one entrypoint). The new reports are `reports/forecasting_comparison_v2.csv` and `reports/forecasting_selection_v2.json`; older reports remain intact.
6. Run `python -m pytest -q tests/test_forecasting.py` (isolated synthetic fixtures, no local database writes). Run the existing `python -m pytest -q tests/test_api.py` separately; it creates/drops its dedicated test DB. Never run tests against your real demo DB. Stop the server before the existing API tests.
7. Start the backend in your project root: `$env:DATABASE_URL = 'sqlite:///D:/Final_year_project/emergency_demo.db'` then `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001`. Open `http://127.0.0.1:8001/docs`.

## API
`POST /forecasting/predict`: `{ "hospital_id": 1021, "model": "auto" }` is an illustrative request only; use a real DB ID from the mapping. `model` can be `auto`, `xgboost`, `random_forest`, or `persistence`. The optional `as_of` is an exact hourly historical simulation timestamp such as `2026-03-20T12:00:00`, without timezone offset. Omit to use latest eligible historical observation. It does not forecast the real current time.

Find the actual DB ID corresponding to a hospital with history:
```powershell
$sample = Import-Csv .\data\processed\test.csv | Select-Object -First 1
$map = Import-Csv .\data\hospital_db_mapping.csv | Where-Object { $_.hospital_id -eq $sample.hospital_id } | Select-Object -First 1
$id = [int]$map.db_id
$body = @{ hospital_id = $id; model = 'xgboost'; as_of = $sample.timestamp } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8001/forecasting/predict' -Method Post -ContentType 'application/json' -Body $body
```

- HTTP 200/status `ok`: historical observed beds, forecast timestamp (exactly one hour later), bounded integer predicted beds, model name, validation-selected model, evaluation period and separate current database snapshot.
- HTTP 200/status `unavailable`: no mapping, no eligible observation with required history, or hospital not represented in training. `predicted_available_beds` is null; never invent a forecast or substitute the database snapshot.
- HTTP 404: database hospital ID not found.
- HTTP 422: invalid input, unsupported model, non-hourly timestamp or timezone-aware timestamp.
- HTTP 503: missing mapping/history/model or invalid artifact/data; inspect server logs.

## Acceptance checks
- Existing APIs `/health`, `/hospitals`, `/ambulances`, `/nlp/predict` still work. Original user counts should remain 4483 hospitals / 506 ambulances if the original seed records are present.
- Forecast endpoint works for an actually mapped hospital and all three selectable methods.
- Uncovered hospital returns unavailable, not a fake value. No database mutation or real-world dispatch.
- Model selection is based on validation MAE (RMSE breaks ties). Persistence won MAE on the original synthetic dataset; XGBoost is the best ML model and has the lowest test RMSE. Report all results, not a clinical accuracy claim.
- Historical forecasts cover only 100 hospitals, only next-hour general beds. No ICU forecast or live bed feed exists.

## Commit and PR
After reviewing/testing, stage only intended source files and reports. Never stage data/, models/, databases, .venv/, or credentials. `git diff --cached` before committing. `git commit -m "feat: integrate hospital capacity forecasting API"`; `git push -u origin feature/forecasting-integration`. Open a PR with base main and compare feature/forecasting-integration, request a teammate's review, and do not merge until reviewed. Document which local tests passed.

## Validation performed for this package
Using Python 3.13, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, FastAPI 0.128.2: six automated tests passed in a disposable reconstruction of the starter/NLP app. Both models were retrained on all 216,000 original raw synthetic observations. A separate temporary SQLite DB was populated with 4477 hospitals and 500 ambulances; the registered app returned HTTP 200 predictions for auto, XGBoost and Random Forest and an unavailable response for an uncovered hospital. This is not a test of the actual Windows checkout or a remote CI run. The GitHub connector refused branch creation (403); the user must push from their local account.
