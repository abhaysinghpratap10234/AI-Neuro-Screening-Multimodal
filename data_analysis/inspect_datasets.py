
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"
OUTPUT_DIR = PROJECT_DIR / "data_analysis"

summary = []

for dataset_folder in DATASETS_DIR.iterdir():
    if not dataset_folder.is_dir():
        continue

    csv_files = list(dataset_folder.rglob("*.csv"))

    for file in csv_files:
        try:
            df = pd.read_csv(file)

            summary.append({
                "Dataset": dataset_folder.name,
                "File": file.name,
                "Rows": len(df),
                "Columns": len(df.columns),
                "Column Names": ", ".join(df.columns),
                "Missing Values": int(df.isnull().sum().sum()),
                "File Size (KB)": round(file.stat().st_size / 1024, 2)
            })

        except Exception as error:
            print(f"Could not read {file.name}: {error}")

summary_df = pd.DataFrame(summary)

output_file = OUTPUT_DIR / "dataset_summary.xlsx"
summary_df.to_excel(output_file, index=False)

print("\nDataset summary created successfully!")
print("Saved at:", output_file)
print("Total CSV files inspected:", len(summary_df))
