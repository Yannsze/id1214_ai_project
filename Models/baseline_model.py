
import pandas as pd
import numpy as np 
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss


#Step 1: load the symmetrically doubled dataset from pase 1 to train this model
df = pd.read_csv("../cleaned_rallies.csv")
dfTest = pd.read_csv("../Test_rallies.csv")

#Defining inputs and outputs, x takes all the inputs from the data and y give sthe outcomes
input_features = ["set_num", "rally_num", "focal_score", "opp_score", "focal_serving"]
x_train = df[input_features]
y_train = df["outcome"]

#Initializing regularized MLR model
baseline_model = LogisticRegression(max_iter=1000)

#Training of model
print("Training regularized MLR model on unbiased dataset....")
baseline_model.fit(x_train, y_train)
print("Training Completed!")




#Defining test inputs - to determine probability 
x_test = dfTest[input_features]
y_test = dfTest["outcome"]

# Predict probability using fully trained model (on ShuttleSet22)
probabilities = baseline_model.predict_proba(x_test)

# Predictions of actual classes for accuracy
predictions = baseline_model.predict(x_test)

#put probablities into clean table with outcomes
predictions_df = pd.DataFrame(probabilities, columns=baseline_model.classes_)
predictions_df["actual_outcome"] = y_test.values
print("\nFirst 10 rows of predicted  probabilities:")
print(predictions_df.head(10))

# Evaluating with brier score and log loss
# Accuracy - did the model guess correctly? Compares the highest probability with the actual outcome
accuracy = accuracy_score(y_test, predictions)

# Log loss - how confident was the model? And was it right? (Lower = high probability of correct + actual correct) - negative logarithm -> 0
loss = log_loss(
    y_test,
    probabilities,
    labels=baseline_model.classes_
)

# Brier score - how far were the probabilities from reality? (The further = the higher)
y_test_onehot = pd.get_dummies(y_test).reindex(
    columns=baseline_model.classes_,
    fill_value=0
).to_numpy()

brier = np.mean(
    np.sum((probabilities - y_test_onehot) ** 2, axis=1)
)

print("\nLogistic Regression Evaluation")
print("--------------------")
print(f"Test Accuracy:  {accuracy:.4f}")
print(f"Test Log Loss:  {loss:.4f}")
print(f"Test Brier:     {brier:.4f}")

Path("models").mkdir(exist_ok=True)

joblib.dump(baseline_model, "models/logistic_model.pkl")

print("Model saved!")


