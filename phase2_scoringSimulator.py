# Simulating scoring matches


import random
import joblib
import torch
import pandas as pd

from torch import nn


def game_finished(score_a, score_b):
    # Reached 30 points
    if max(score_a, score_b) == 30:
        return True

    # Reached at least 21 with a 2-point lead
    if max(score_a, score_b) >= 21:
        if abs(score_a - score_b) >= 2:
            return True

    return False


def simulate_game(model, scaler, label_encoder,
                  features, starting_server="A"):

    score_a, score_b = 0, 0
    server = starting_server

    # Continues until the game finishes
    while not game_finished(score_a, score_b):

        # Construct current model inputs
        row = features.copy()
        row["focal_score"] = score_a
        row["opp_score"] = score_b
        row["focal_serving"] = int(server == "A")

        # Get model probabilities
        X = pd.DataFrame([row])
        probabilities = model.predict_proba(X)[0]

        classes = model.classes_

        # Sum categories that award A or B a point
        p_a = sum(
            probabilities[i]
            for i, outcome in enumerate(classes)
            if outcome in [
                "focal_early_net",
                "focal_early_out",
                "focal_later_net",
                "focal_later_out",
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

    return score_a, score_b

# Logistic Regression
baseline_model = joblib.load("Models/models/logistic_model.pkl")

print("Logistic Regression loaded!")

# ANN

