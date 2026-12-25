
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_FILE = Path("dataset_summary.txt")

with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

    report.write("HOSPITAL DATASET INSPECTION REPORT\n")

    files = [
        f for f in DATA_DIR.rglob("*")
        if f.is_file()
    ]

    report.write(f"\nTotal files found: {len(files)}\n")

    for file in files:

        report.write("\n" + "=" * 70 + "\n")
        report.write(f"FILE: {file}\n")
        report.write("=" * 70 + "\n")

        try:
            if file.name.lower().endswith(".csv.gz"):
                df = pd.read_csv(file, compression="gzip", nrows=5)

            elif file.suffix.lower() == ".csv":
                df = pd.read_csv(file, nrows=5)

            elif file.suffix.lower() in [".xlsx", ".xls"]:
                df = pd.read_excel(file, nrows=5)

            else:
                report.write("Unsupported format\n")
                continue

            report.write("\nCOLUMNS:\n")
            report.write(str(df.columns.tolist()))

            report.write("\n\nDATA TYPES:\n")
            report.write(str(df.dtypes))

            report.write("\n\nFIRST 5 RECORDS:\n")
            report.write(df.to_string(index=False))

            report.write("\n")

        except Exception as e:
            report.write(f"\nERROR: {e}\n")

print("Inspection completed!")
print(f"Total files found: {len(files)}")
print(f"Full report saved at: {OUTPUT_FILE}")
