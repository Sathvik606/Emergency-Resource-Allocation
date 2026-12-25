
import pandas as pd
import joblib
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

# Choose the model after comparing both models.
# Change to "random_forest" if Random Forest performs better.
MODEL_NAME = "xgboost"

MODEL_PATHS = {
    "random_forest": MODEL_DIR / "random_forest.pkl",
    "xgboost": MODEL_DIR / "xgboost.pkl"
}

FEATURE_PATHS = {
    "random_forest": MODEL_DIR / "feature_columns.pkl",
    "xgboost": MODEL_DIR / "xgboost_feature_columns.pkl"
}

TARGET = "target_available_beds"


def prepare_features(data):
    """Apply the same basic feature preparation used during training."""

    df = data.copy()

    # Remove target and timestamp columns not used for prediction
    df = df.drop(
        columns=[TARGET, "next_timestamp"],
        errors="ignore"
    )

    # Convert datetime columns into numerical features
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            df[column] = pd.to_datetime(df[column])

            df[f"{column}_year"] = df[column].dt.year
            df[f"{column}_month"] = df[column].dt.month
            df[f"{column}_day"] = df[column].dt.day
            df[f"{column}_weekday"] = df[column].dt.dayofweek
            df[f"{column}_hour"] = df[column].dt.hour

            df = df.drop(columns=[column])

    # Convert Boolean columns to integers
    for column in df.select_dtypes(include=["bool"]).columns:
        df[column] = df[column].astype("int64")

    return df


def load_forecasting_model(model_name=MODEL_NAME):

    if model_name not in MODEL_PATHS:
        raise ValueError("Model must be random_forest or xgboost")

    model_path = MODEL_PATHS[model_name]
    feature_path = FEATURE_PATHS[model_name]

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    model = joblib.load(model_path)
    feature_columns = joblib.load(feature_path)

    return model, feature_columns


def predict_available_beds(input_data, model_name=MODEL_NAME):

    """
    Predict next-hour hospital bed availability.

    input_data: dictionary or pandas DataFrame containing
                the same input features used during training.
    """

    model, feature_columns = load_forecasting_model(model_name)

    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        input_df = input_data.copy()
    else:
        raise TypeError("Input must be a dictionary or DataFrame")

    X = prepare_features(input_df)

    # Match the exact feature order used during training
    X = X.reindex(columns=feature_columns)

    predictions = model.predict(X)

    # Bed availability cannot be negative
    predictions = [max(0, round(float(p))) for p in predictions]

    return predictions


if __name__ == "__main__":

    # Load one sample from the processed test dataset
    test_path = DATA_DIR / "test.csv"

    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    test_data = pd.read_csv(test_path)

    sample = test_data.iloc[[0]]

    # Get actual value for checking the sample prediction
    actual = None
    if TARGET in sample.columns:
        actual = sample[TARGET].iloc[0]

    prediction = predict_available_beds(sample)

    print("\n========== HOSPITAL BED FORECAST ==========")
    print("Selected model:", MODEL_NAME)
    print("Predicted available beds next hour:", prediction[0])

    if actual is not None:
        print("Actual target available beds:", actual)

    print("\nPrediction completed successfully!")
