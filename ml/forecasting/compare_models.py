"""Display version-2 results without overwriting NLP or legacy forecasting reports."""
import json
import pandas as pd
from ml.forecasting.features import ROOT

if __name__ == "__main__":
    print(pd.read_csv(ROOT / "reports" / "forecasting_comparison_v2.csv").to_string(index=False))
    selection = json.loads((ROOT / "reports" / "forecasting_selection_v2.json").read_text(encoding="utf-8"))
    print("Selected on validation:", selection["selected_model"])
