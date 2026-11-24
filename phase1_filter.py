from pathlib import Path
import pandas as pd

base_dir = Path(__file__).resolve().parent / "CoachAI"

ShuttleSet = base_dir / "ShuttleSet/set"
ShuttleSet22 = base_dir / "ShuttleSet22/set"

df1 = pd.read_csv(ShuttleSet / "match.csv")
df2 = pd.read_csv(ShuttleSet22 / "match.csv")

videos_1 = set(df1["video"].dropna().astype(str).str.strip())
videos_2 = set(df2["video"].dropna().astype(str).str.strip())

duplicated_videos = sorted(videos_1 & videos_2)

for video in duplicated_videos:
    print(video)