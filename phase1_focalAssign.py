from pathlib import Path
import pandas as pd

# Symmetric doubling - in a single match set focal point = Side A, oppoent = Side B. Then focal point = Side B, opponent = Side A
# 50% is winner, 50% is loser. It doesn't learn that A is winner

# Assign errors (early out, early net / later out, later net)

base_dir = Path(__file__).resolve().parent / "CoachAI"
shuttle_dir = base_dir / "ShuttleSet/set"

LOSE_REASON_MAP = {
    "出界": "out", # outside court lines
    "掛網": "net", # net caught
    "未過網": "net", # didn't pass the net
    "對手落地致勝": "other", # opponent shuts landed clear win
    "對手落地判斷失誤": "other", # opponent misjuedge landing spot
    "落點判斷失誤": "other", # misjudged landign spot
    "犯規": "other", # fault
}

# Finding all the sets in each match
sets_file = sorted(
    p for p in shuttle_dir.rglob("*.csv")
    if p.name not in {"match.csv", "homography.csv"}
)

def load_set_csv(file_path: Path) -> pd.DataFrame:
    # Extract video names to match_id
    df = pd.read_csv(file_path)
    df["match_id"] = file_path.parent.name

    # Extract integer for set_num
    suffix = file_path.stem.removeprefix("set")
    df["set_num"] = int(suffix) 
    return df

def strokes_to_rally(strokes_df: pd.DataFrame) -> pd.DataFrame:
    df = strokes_df.sort_values(["match_id", "set_num", "rally", "ball_round"])

    rallies = []
    group_cols = ["match_id", "set_num", "rally"]

    # Group rows that share match_id, set_num and rally_num
    for (match_id, set_num, rally_num), rally_strokes in df.groupby(group_cols, sort=False):
        first_stroke = rally_strokes.iloc[0]
        last_stroke = rally_strokes.iloc[-1]

        # Find out if it's early or later strokes
        n_strokes = len(rally_strokes)
        early_end = n_strokes <= 4

        winner = last_stroke["getpoint_player"]
        loser = "B" 

        raw_reason = str(last_stroke.get("lose_reason", "")).strip()
        mapped_reason = LOSE_REASON_MAP.get(raw_reason, "other")

        if early_end and "net" in mapped_reason:
            outcome_a = "focal_early_net" if loser == "A" else "opp_early_net"
        elif early_end and "out" in mapped_reason:
            outcome_a = "focal_early_out" if loser == "A" else "opp_early_out"
        else:
            outcome_a = "focal_other_win" if winner == "A" else "opp_other_win"

        rallies.append({
            "match_id": match_id,
            "set_num": set_num,
            "rally_num": rally_num,
            "server_a": first_stroke["server"],
            "rally_winner": winner,
            "lose_reason": mapped_reason,
            "outcome_a": outcome_a,
        })

    return pd.DataFrame(rallies)

all_rallies = []

for i, file_path in enumerate(sets_file, start=1):
    print(f"{i} Reading:", file_path)
    df = load_set_csv(file_path)
    all_rallies.append(strokes_to_rally(df))

rallies_df = pd.concat(all_rallies, ignore_index=True)
print(rallies_df.head())
print("Total rallies:", len(rallies_df))