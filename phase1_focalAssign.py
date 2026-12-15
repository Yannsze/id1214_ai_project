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
    "對手落地致勝": "other", # opponent shot landed clear win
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

    # Group by set first so score resets to 0-0 at the start of each set
    for (match_id, set_num), set_strokes in df.groupby(["match_id", "set_num"], sort=False):
        score_a, score_b = 0, 0

        # Now iterate through each rally in that set in order
        for rally_num, rally_strokes in set_strokes.groupby("rally", sort=False):
            first_stroke = rally_strokes.iloc[0]
            last_stroke = rally_strokes.iloc[-1]

            n_strokes = len(rally_strokes)
            early_end = n_strokes <= 4
            later_end = n_strokes > 4

            winner = last_stroke["getpoint_player"]
            loser = "B" if winner == "A" else "A"

            raw_reason = str(last_stroke.get("lose_reason", "")).strip()
            mapped_reason = LOSE_REASON_MAP.get(raw_reason, "other")

            if early_end and mapped_reason == "net":
                outcome_a = "focal_early_net" if loser == "A" else "opp_early_net"
            elif early_end and mapped_reason == "out":
                outcome_a = "focal_early_out" if loser == "A" else "opp_early_out"
            elif later_end and mapped_reason == "net":
                outcome_a = "focal_later_net" if loser == "A" else "opp_later_net"
            elif later_end and mapped_reason == "out":
                outcome_a = "focal_later_out" if loser == "A" else "opp_later_out"
            else:
                outcome_a = "focal_other_win" if winner == "A" else "opp_other_win"

            rallies.append({
                "match_id": match_id,
                "set_num": set_num,
                "rally_num": rally_num,
                "pre_score_a": score_a,
                "pre_score_b": score_b,
                "server_a": first_stroke["server"],
                "rally_winner": winner,
                "lose_reason": mapped_reason,
                "outcome_a": outcome_a,
            })

            # Update score AFTER recording pre_score_a / pre_score_b
            if winner == "A":
                score_a += 1
            elif winner == "B":
                score_b += 1

    return pd.DataFrame(rallies)

# Symmetric rallies
FLIP_OUTCOME = {
    "focal_early_net": "opp_early_net",
    "opp_early_net": "focal_early_net",

    "focal_early_out": "opp_early_out",
    "opp_early_out": "focal_early_out",

    "focal_later_net": "opp_later_net",
    "opp_later_net": "focal_later_net",

    "focal_later_out": "opp_later_out",
    "opp_later_out": "focal_later_out",

    "focal_other_win": "opp_other_win",
    "opp_other_win": "focal_other_win",
}

def symmetric_double_rallies(rallies_with_scores: pd.DataFrame) -> pd.DataFrame:
    doubled_rows = []

    for _, r in rallies_with_scores.iterrows():
        # Perspective 1: focal = A, opponent = B
        doubled_rows.append({
            "match_id": r["match_id"],
            "set_num": r["set_num"],
            "rally_num": r["rally_num"],
            "focal_side": "A",
            "opp_side": "B",
            "focal_score": r["pre_score_a"],
            "opp_score": r["pre_score_b"],
            "focal_serving": int(r["server_a"] == "A"),
            "focal_won_rally": int(r["rally_winner"] == "A"),
            "lose_reason": r["lose_reason"],
            "outcome": r["outcome_a"],
        })

        # Perspective 2: focal = B, opponent = A
        doubled_rows.append({
            "match_id": r["match_id"],
            "set_num": r["set_num"],
            "rally_num": r["rally_num"],
            "focal_side": "B",
            "opp_side": "A",
            "focal_score": r["pre_score_b"],
            "opp_score": r["pre_score_a"],
            "focal_serving": int(r["server_a"] == "B"),
            "focal_won_rally": int(r["rally_winner"] == "B"),
            "lose_reason": r["lose_reason"],
            "outcome": FLIP_OUTCOME[r["outcome_a"]],
        })

    return pd.DataFrame(doubled_rows)

all_rallies = []
double_rallies = []

for i, file_path in enumerate(sets_file, start=1):
    print(f"{i} Reading:", file_path)
    df = load_set_csv(file_path)
    rally_df = strokes_to_rally(df)
    all_rallies.append(rally_df)
    double_rallies.append(symmetric_double_rallies(rally_df))

rallies_df = pd.concat(all_rallies, ignore_index=True)
double_rallies_df = pd.concat(double_rallies, ignore_index=True)
print(rallies_df.head())
print(double_rallies_df.head())
print("Total rallies:", len(rallies_df))
print("Total doubled training rows:", len(double_rallies_df))

#Adding export here for models
double_rallies_df. to_csv("Cleaned_rallies.csv", index =False)
print("Saved dataset to Cleaned_rallies.csv!")

print(double_rallies_df["outcome"].value_counts())