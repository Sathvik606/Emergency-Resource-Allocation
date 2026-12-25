
import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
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

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# =====================================================
# 2. LOAD DATASETS
# =====================================================

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)


# =====================================================
# 3. VALIDATE TARGET
# =====================================================

for name, df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    if TARGET not in df.columns:
        raise ValueError(f"{TARGET} missing in {name} dataset.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df[TARGET].isna().any():
        raise ValueError(f"Invalid target values in {name} dataset.")

    if not np.isfinite(df[TARGET]).all():
        raise ValueError(f"Infinite target values in {name} dataset.")

    if (df[TARGET] < 0).any():
        raise ValueError(f"Negative bed availability in {name} dataset.")


# =====================================================
# 4. SEPARATE FEATURES AND TARGET
# =====================================================

drop_cols = [TARGET] + [
    col for col in DROP_COLUMNS if col in train_df.columns
]

X_train = train_df.drop(columns=drop_cols)
y_train = train_df[TARGET]

X_val = val_df.drop(columns=drop_cols, errors="ignore")
y_val = val_df[TARGET]

X_test = test_df.drop(columns=drop_cols, errors="ignore")
y_test = test_df[TARGET]

if set(X_train.columns) != set(X_val.columns):
    raise ValueError("Validation features do not match training features.")

if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Test features do not match training features.")

X_val = X_val[X_train.columns]
X_test = X_test[X_train.columns]


# =====================================================
# 5. DATETIME CONVERSION
# =====================================================

def convert_datetime_features(df):

    df = df.copy()

    for col in list(df.columns):

        is_datetime = pd.api.types.is_datetime64_any_dtype(df[col])

        if (
            not is_datetime
            and (
                pd.api.types.is_object_dtype(df[col])
                or pd.api.types.is_string_dtype(df[col])
            )
        ):
            parsed = pd.to_datetime(df[col], errors="coerce")

            if parsed.notna().mean() >= 0.80:
                df[col] = parsed
                is_datetime = True

        if is_datetime:
            dt = pd.to_datetime(df[col], errors="coerce")

            df[f"{col}_year"] = dt.dt.year
            df[f"{col}_month"] = dt.dt.month
            df[f"{col}_day"] = dt.dt.day
            df[f"{col}_weekday"] = dt.dt.dayofweek
            df[f"{col}_hour"] = dt.dt.hour

            df.drop(columns=[col], inplace=True)

    return df


X_train = convert_datetime_features(X_train)
X_val = convert_datetime_features(X_val)
X_test = convert_datetime_features(X_test)


# =====================================================
# 6. CONVERT BOOLEAN COLUMNS
# =====================================================

def convert_boolean_columns(df):

    df = df.copy()

    bool_cols = df.select_dtypes(include=["bool"]).columns

    for col in bool_cols:
        df[col] = df[col].astype("int64")

    return df


X_train = convert_boolean_columns(X_train)
X_val = convert_boolean_columns(X_val)
X_test = convert_boolean_columns(X_test)


# =====================================================
# 7. MATCH FEATURES
# =====================================================

if set(X_train.columns) != set(X_val.columns):
    raise ValueError("Validation feature mismatch.")

if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Test feature mismatch.")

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
# 9. PREPROCESSING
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
# 10. XGBOOST MODEL
# =====================================================

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", xgb_model)
    ]
)


# =====================================================
# 11. TRAIN MODEL
# =====================================================

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

print("XGBoost training completed successfully!")


# =====================================================
# 12. EVALUATION
# =====================================================

def evaluate_model(model, X, y, name):

    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    print(f"\n========== {name} RESULTS ==========")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Dataset": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# =====================================================
# 13. VALIDATION AND TEST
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

model_path = "models/xgboost.pkl"

joblib.dump(model, model_path)

joblib.dump(
    X_train.columns.tolist(),
    "models/xgboost_feature_columns.pkl"
)

print("\nXGBoost model saved successfully!")
print("Model location:", model_path)


# =====================================================
# 15. SAVE RESULTS
# =====================================================

results = pd.DataFrame([
    validation_results,
    test_results
])

results.to_csv(
    "reports/xgboost_results.csv",
    index=False
)

print("\nXGBoost evaluation results saved successfully!")

print("\nXGBoost execution completed!")
