
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load model evaluation results
rf_path = REPORT_DIR / "random_forest_results.csv"
xgb_path = REPORT_DIR / "xgboost_results.csv"

if not rf_path.exists() or not xgb_path.exists():
    raise FileNotFoundError(
        "Train both Random Forest and XGBoost before comparison."
    )

rf = pd.read_csv(rf_path)
xgb = pd.read_csv(xgb_path)

# Display original results
print("\nRANDOM FOREST RESULTS")
print(rf.to_string(index=False))

print("\nXGBOOST RESULTS")
print(xgb.to_string(index=False))

# Expected columns: Dataset, MAE, RMSE, R2
# Normalize dataset labels
rf["Model"] = "Random Forest"
xgb["Model"] = "XGBoost"

comparison = pd.concat([rf, xgb], ignore_index=True)

# Save comparison
comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# Compare test results
test_results = comparison[
    comparison["Dataset"].str.lower() == "test"
]

if test_results.empty:
    print("\nNo test rows found. Check the Dataset column.")
else:
    best_model = test_results.sort_values(
        by=["MAE", "RMSE"],
        ascending=True
    ).iloc[0]

    print("\n========== BEST MODEL ==========")
    print("Model:", best_model["Model"])
    print("MAE:", best_model["MAE"])
    print("RMSE:", best_model["RMSE"])
    print("R2:", best_model["R2"])

print("\nComparison report saved in reports/model_comparison.csv")
