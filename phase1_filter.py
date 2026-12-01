from pathlib import Path
import pandas as pd
import shutil

match_path = "match.csv"

base_dir = Path(__file__).resolve().parent / "CoachAI"

ShuttleSet = base_dir / "ShuttleSet/set"
ShuttleSet22 = base_dir / "ShuttleSet22/set"

# Read the columns
df1 = pd.read_csv(ShuttleSet / match_path)
df2 = pd.read_csv(ShuttleSet22 / match_path)

# Find duplicate
videos_1 = set(df1["video"].astype(str).str.strip())
videos_2 = set(df2["video"].astype(str).str.strip())

duplicated_videos = sorted(videos_1 & videos_2)

# Remove duplicates from ShuttleSet22
for video in duplicated_videos:
    target = ShuttleSet22 / video

    if target.is_dir():
        shutil.rmtree(target)
        print(f"Removed folder: {target}")
    elif target.is_file():
        target.unlink()
        print(f"Removed file: {target}")
    else:
        print(f"Not found in ShuttleSet22/set: {target}")

# Check that it only contains 50 matches in ShuttleSet22
remaining_folders = sorted(p.name for p in ShuttleSet22.iterdir() if p.is_dir())
for i, folder_name in enumerate(remaining_folders, start=1):
    print(f"{i}. {folder_name}")