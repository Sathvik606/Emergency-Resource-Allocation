
import pandas as pd
from pathlib import Path

file_path = Path("data/hospital_history.csv")

df = pd.read_csv(file_path)

# Convert timestamp
df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Total hospitals:", df["hospital_id"].nunique())

print("\nDate range:")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========")
print("Duplicate records:", df.duplicated().sum())

print("\n========== SIMULATION STATUS ==========")
print(df["simulation"].value_counts(dropna=False))

print("\n========== HOSPITAL RECORD COUNTS ==========")
print(df.groupby("hospital_id").size().describe())

print("\n========== BED CAPACITY SUMMARY ==========")
print(df[[
    "total_beds",
    "arrivals",
    "discharges",
    "available_beds"
]].describe())

print("\n========== CAPACITY VALIDATION ==========")

print(
    "Available beds greater than total beds:",
    (df["available_beds"] > df["total_beds"]).sum()
)

print(
    "Negative available beds:",
    (df["available_beds"] < 0).sum()
)

print("\n========== SAMPLE HOSPITAL RECORDS ==========")

hospital_id = df["hospital_id"].iloc[0]

print(
    df[df["hospital_id"] == hospital_id]
    .sort_values("timestamp")
    .head(10).to_string(index=False)
)

print("\n========== A" \
"NALYSIS COMPLETED ==========")
