# Simulating scoring matches using Monto-carlo best of 3 badminton simulator
import random
import joblib
import torch
import pandas as pd
from torch import nn

#NN architecture used to load the trained ANN pyTorch
class NeuralNetworkforBadminton(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(inputs, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, outputs),
        )
    def forward(self, x):
        return self.net(x)

#Check badminton scoring rule: first to 30, or >= 21 with at least a 2 point lead
def game_finished(score_a, score_b):
    # Reached 30 points
    if max(score_a, score_b) == 30:
        return True

    # Reached at least 21 with a 2-point lead
    if max(score_a, score_b) >= 21:
        if abs(score_a - score_b) >= 2:
            return True

    return False

#Counterfactual helper: reduce a target error probability by 15% reduction
def error_reduction(probabilities, classes, target_outcomes, reduction=0.15):
    probab = probabilities.copy()
    index_num = list(classes).index(target_outcomes)
    probab[index_num] *= (1-reduction)
    return probab / probab.sum()

#Simulate a single game rally by rally until game finished is true
def simulate_game(
        model, 
        scaler, 
        label_encoder,
        features, starting_server="A", 
        set_num=1, 
        start_score_a=0, 
        start_score_b=0,
        counterfactual_outcome=None, 
        counterfactual_reduction=0.15,
    ):
        rally_num = 1
        score_a, score_b = start_score_a, start_score_b 
        server = starting_server

        # Continues until the game finishes
        while not game_finished(score_a, score_b):

        # Construct current model inputs
            row = features.copy()
            row["set_num"] = set_num
            row["rally_num"] = rally_num
            row["focal_score"] = score_a
            row["opp_score"] = score_b
            row["focal_serving"] = int(server == "A")

            # Get outcome probabilities from models
            X = pd.DataFrame([row])
            if scaler is not None and label_encoder is not None:
               X_scaled = scaler.transform(X)
               with torch.no_grad():
                    probabilities = torch.softmax(model(torch.FloatTensor(X_scaled)), dim=1).numpy()[0]
               classes = label_encoder.classes_
            else:    
                probabilities = model.predict_proba(X)[0]
                classes = model.classes_
            #Apply counterfactual error reduction 
            if counterfactual_outcome is not None:
                probabilities = error_reduction(
                    probabilities, classes, counterfactual_outcome, counterfactual_reduction
                )     

             # Sum categories that award A or B a point
            p_a = sum(
                probabilities[i]
                for i, outcome in enumerate(classes)
                if outcome 
                in [
                    "opp_early_net",
                    "opp_early_out",
                    "opp_later_net",
                    "opp_later_out",
                    "focal_other_win"
                ]
            )

             # Randomly determine rally winner
            winner = "A" if random.random() < p_a else "B"

            if winner == "A":
                score_a += 1
            else:
                score_b += 1

             # Rally winner serves next
            server = winner
            rally_num += 1

        return score_a, score_b, server

#Best of 3 simulation (using either regression or ANN) and track total margin fo player 
def simulate_match(
    model, 
    scaler, 
    label_encoder, 
    features, 
    starting_server="A", 
    target_set=1,
    start_score_a=0, 
    start_score_b=0, 
    counterfactual_outcome=None, 
    counterfactual_reduction=0.15,
):
    games_a, games_b = 0, 0     
    point_difference = 0         # Cumulative (score_a - score_b) across played sets
    server = starting_server

    # Loop over up to 3 sets (set_num = 1, 2, 3)
    for set_num in range (1, 4):
        init_a = start_score_a if set_num == target_set else 0
        init_b = start_score_b if set_num == target_set else 0

        scorePlayerA, scorePlayerB, next_server = simulate_game( 
            model, 
            features=features, 
            scaler=scaler, 
            label_encoder=label_encoder,
            starting_server=server, 
            set_num=set_num,
            start_score_a=init_a,
            start_score_b=init_b,
            counterfactual_outcome=counterfactual_outcome, 
            counterfactual_reduction=counterfactual_reduction,
        )

        # Accumulate point margin for Player A
        point_difference += scorePlayerA - scorePlayerB 
        server = next_server

       # Award the set to whichever player scored higher
        if scorePlayerA > scorePlayerB:
            games_a += 1
        else:
            games_b += 1

        #Break early if either player has won 2 sets
        if games_a ==2 or games_b ==2:
            break

        # Return True if Player A won the match (plus total point diff)
    return games_a > games_b, point_difference    

 #Using Monto carlo simulation to run n matches to get win rate and avegae point margin   
def run_simulation(
    model, 
    features, 
    scaler=None, 
    label_encoder=None, 
    n_matches=2000, 
    counterfactual_outcome=None, 
    counterfactual_reduction=0.15,
):
        print(f"Running {n_matches} matches (counterfactual={counterfactual_outcome})...")
        results = [
            simulate_match(
               model, 
               features=features, 
               scaler=scaler, 
               label_encoder=label_encoder, 
               counterfactual_outcome=counterfactual_outcome, 
               counterfactual_reduction=counterfactual_reduction,
            ) 
            for _ in range(n_matches)
        ]
        wins_a, differnces_a = zip(*results)

        win_rate_a = sum(wins_a) / n_matches
        win_rate_b = 1 - win_rate_a
        avg_diff_a = sum(differnces_a) / n_matches
        avg_diff_b = -avg_diff_a

        return win_rate_a, win_rate_b, avg_diff_a, avg_diff_b


# Load Logistic Regression
baseline_model = joblib.load("models/logistic_model.pkl")
print("Logistic Regression loaded!")

# Load ANN
input_features = joblib.load("models/input_features.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

ann_model = NeuralNetworkforBadminton(len(input_features), len(label_encoder.classes_),)
ann_model.load_state_dict(torch.load("models/ann_model.pth", map_location="cpu"))
ann_model.eval()
print("ANN loaded!")

# Initial game/rally state at the start of a match (Player A serving)
starting_features = {
    "set_num": 1,
    "rally_num": 1,
    "focal_score": 0,
    "opp_score": 0,
    "focal_serving": 1, 
}

#Result to format single simulation summaery line
def show_results(name, win_a, win_b, diff_a, diff_b):
    winner, loser = ("Player A", "Player B") if win_a >= win_b else ("Player B", "Player A")
    print(
        f"{name}: A {win_a: .1%} ({diff_a:+.2f}) | B {win_b: .1%} ({diff_b:+.2f}) "
         f"-> More wins: {winner}, More losses: {loser}"
    )


# Compare baseline (0% reduction) vs. -15% early net and -15% early out for each model
n = 2000
for label, model, scaler, label_encoder, in [
    ("Logistic Regression", baseline_model, None, None),
    ("ANN", ann_model, scaler, label_encoder),
]:
    # 1. Baseline simulation (no error reduction)
    basel_winA, basel_winB, basel_diffA, basel_diffB = run_simulation(
        model, starting_features, scaler=scaler, label_encoder=label_encoder, n_matches=n
    )

    # 2. Counterfactual simulation: 15% fewer focal_early_net errors
    net_winA, net_winB, net_diffA, net_diffB_ = run_simulation(
        model, 
        starting_features, 
        scaler=scaler, 
        label_encoder=label_encoder, 
        n_matches=n, 
        counterfactual_outcome="focal_early_net"
    )

    # 3. Counterfactual simulation: 15% fewer focal_early_out errors
    out_winA, out_winB, out_diffA, out_diffB = run_simulation(
        model, 
        starting_features, 
        scaler=scaler, 
        label_encoder=label_encoder, 
        n_matches=n, 
        counterfactual_outcome="focal_early_out"
    )

    #Output summary
    print(f"\n------------- {label} ---------------")
    print("[1. Baseline Simulation - Best of 3]")
    print(f"    Win rate   : Player A {basel_winA:.1%} | Player B {basel_winB:.1%}")
    print(f"    Point diff    : Player A {basel_diffA:+.2f} | Player B {basel_diffB:+.2f}")

    print("[2. Counterfactual After -15% focal_early_net Reduction]")
    print(f"    New result : Player A {net_winA:.1%} | Point diff {net_diffA:+.2f}")
    print(f"    Difference : Win gain {net_winA - basel_winA:+.1%} | Point diff change {net_diffA - basel_diffA:+.2f}")

    print("[3. Counterfactual After -15% focal_early_out Reduction]")
    print(f"    New result : Player A {out_winA:.1%} | Point diff {out_diffA:+.2f}")
    print(f"    Difference : Win gain {out_winA - basel_winA:+.1%} | Point diff change {out_diffA - basel_diffA:+.2f}")