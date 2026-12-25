
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =====================================================
# 1. CONFIGURATION
# =====================================================

TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
TEST_PATH = "data/processed/test.csv"

TARGET = "target_available_beds"
DROP_COLUMNS = ["next_timestamp"]

MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# =====================================================
# 2. LOAD DATASETS
# =====================================================

print("Loading processed datasets...")

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nDataset shapes:")
print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)


# =====================================================
# 3. VALIDATE TARGET
# =====================================================

if TARGET not in train_df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

for name, df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    if TARGET not in df.columns:
        raise ValueError(f"{TARGET} missing from {name} dataset.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df[TARGET].isna().any():
        raise ValueError(f"Missing or invalid target values in {name} dataset.")

    if not np.isfinite(df[TARGET]).all():
        raise ValueError(f"Infinite target values in {name} dataset.")

    if (df[TARGET] < 0).any():
        raise ValueError(f"Negative bed availability in {name} dataset.")

    if "beds" in df.columns and (df[TARGET] > df["beds"]).any():
        raise ValueError(
            f"Target available beds exceed total beds in {name} dataset."
        )


# =====================================================
# 4. SEPARATE FEATURES AND TARGET
# =====================================================

columns_to_drop = [TARGET] + [
    col for col in DROP_COLUMNS if col in train_df.columns
]

X_train = train_df.drop(columns=columns_to_drop)
y_train = train_df[TARGET]

X_val = val_df.drop(columns=columns_to_drop, errors="ignore")
y_val = val_df[TARGET]

X_test = test_df.drop(columns=columns_to_drop, errors="ignore")
y_test = test_df[TARGET]

if set(X_train.columns) != set(X_val.columns):
    raise ValueError("Training and validation columns do not match.")

if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Training and testing columns do not match.")

X_val = X_val[X_train.columns]
X_test = X_test[X_train.columns]


# =====================================================
# 5. DATETIME CONVERSION
# =====================================================

def convert_datetime_features(df):
    df = df.copy()

    for column in list(df.columns):

        is_datetime = pd.api.types.is_datetime64_any_dtype(df[column])

        if (
            not is_datetime
            and (
                pd.api.types.is_object_dtype(df[column])
                or pd.api.types.is_string_dtype(df[column])
            )
        ):
            parsed = pd.to_datetime(df[column], errors="coerce")

            if parsed.notna().mean() >= 0.80:
                df[column] = parsed
                is_datetime = True

        if is_datetime:
            dt = pd.to_datetime(df[column], errors="coerce")

            df[f"{column}_year"] = dt.dt.year
            df[f"{column}_month"] = dt.dt.month
            df[f"{column}_day"] = dt.dt.day
            df[f"{column}_weekday"] = dt.dt.dayofweek
            df[f"{column}_hour"] = dt.dt.hour

            df.drop(columns=[column], inplace=True)

    return df


X_train = convert_datetime_features(X_train)
X_val = convert_datetime_features(X_val)
X_test = convert_datetime_features(X_test)


# =====================================================
# 6. CONVERT BOOLEAN COLUMNS
# =====================================================

def convert_boolean_columns(df):
    df = df.copy()

    bool_columns = df.select_dtypes(
        include=["bool"]
    ).columns

    for column in bool_columns:
        df[column] = df[column].astype("int64")

    return df


X_train = convert_boolean_columns(X_train)
X_val = convert_boolean_columns(X_val)
X_test = convert_boolean_columns(X_test)


# =====================================================
# 7. MATCH FEATURE COLUMNS
# =====================================================

if set(X_train.columns) != set(X_val.columns):
    raise ValueError("Features differ after preprocessing in validation data.")

if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Features differ after preprocessing in test data.")

X_val = X_val[X_train.columns]
X_test = X_test[X_train.columns]


# =====================================================
# 8. IDENTIFY FEATURE TYPES
# =====================================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# =====================================================
# 9. PREPROCESSING PIPELINE
# =====================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# =====================================================
# 10. RANDOM FOREST MODEL
# =====================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# =====================================================
# 11. TRAIN MODEL
# =====================================================

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# =====================================================
# 12. EVALUATION FUNCTION
# =====================================================

def evaluate_model(model, X, y, dataset_name):

    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    print(f"\n========== {dataset_name} RESULTS ==========")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Dataset": dataset_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# =====================================================
# 13. VALIDATION AND TEST EVALUATION
# =====================================================

validation_results = evaluate_model(
    model, X_val, y_val, "VALIDATION"
)

test_results = evaluate_model(
    model, X_test, y_test, "TEST"
)


# =====================================================
# 14. SAVE MODEL
# =====================================================

model_path = os.path.join(
    MODEL_DIR, "random_forest.pkl"
)

joblib.dump(model, model_path)

joblib.dump(
    X_train.columns.tolist(),
    os.path.join(MODEL_DIR, "feature_columns.pkl")
)

print("\nRandom Forest model saved successfully!")
print("Model location:", model_path)


# =====================================================
# 15. SAVE EVALUATION RESULTS
# =====================================================

results_df = pd.DataFrame([
    validation_results,
    test_results
])

results_path = os.path.join(
    REPORT_DIR, "random_forest_results.csv"
)

results_df.to_csv(results_path, index=False)

print("\nEvaluation results saved successfully!")
print("Report location:", results_path)


# =====================================================
# 16. COMPLETION
# =====================================================

print("\nRandom Forest execution completed!")
