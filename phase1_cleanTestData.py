from pathlib import Path
import pandas as pd

from phase1_focalAssign import (
    load_set_csv,
    strokes_to_rally,
    symmetric_double_rallies
)

base_dir = Path(__file__).resolve().parent / "CoachAI"
shuttle_dir = base_dir / "ShuttleSet22/set"

# Find all set CSV files
sets_file = sorted(
    p for p in shuttle_dir.rglob("*.csv")
    if p.name not in {"match.csv", "homography.csv"}
)

all_rallies = []
double_rallies = []

for i, file_path in enumerate(sets_file, start=1):
    print(f"{i} Reading:", file_path)

    df = load_set_csv(file_path)
    rally_df = strokes_to_rally(df)

    all_rallies.append(rally_df)
    double_rallies.append(symmetric_double_rallies(rally_df))

# Combine all matches
rallies_df = pd.concat(all_rallies, ignore_index=True)
double_rallies_df = pd.concat(double_rallies, ignore_index=True)

# Export test dataset
double_rallies_df.to_csv("Test_rallies.csv", index=False)

print("Total original rallies:", len(rallies_df))
print("Total doubled rows:", len(double_rallies_df))
print("Test dataset saved!")