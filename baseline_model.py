import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss


#Step 1: load the symmetrically doubled dataset from pase 1 to train this model
df = pd.read_csv("Cleaned_rallies.csv")

#Defining inputs and outputs, x takes all the inputs from the data and y give sthe outcomes
input_features = ["set_num", "rally_num", "focal_score", "opp_score", "focal_serving"]
x = df[input_features]
y = df["outcome"]

#Train/test split and initializing regularized MLR model
#Keeps 80% of badminton rallies for training and holds back 20% unseen rallies for testing.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
baseline_model = LogisticRegression(max_iter=1000)

#Training of model
print("Training regularized MLR model on unbiased dataset....")
baseline_model.fit(x_train, y_train)
print("Training Completed!")


#Evaluate using loss lose and brier score loss
y_prediction_probs = baseline_model.predict_proba(x_test) #get predicted probabilities
test_log_loss = log_loss(y_test, y_prediction_probs) #calculate log loss
#For multiclass brier score, 
y_test_dummies = pd.get_dummies(y_test). values
test_brier_score = np.mean(np.sum((y_prediction_probs - y_test_dummies) ** 2, axis=1)) #mean squared error across all clases
print(f"Evaluation Results")
print(f"Test set Log Loss: {test_log_loss: .4}")
print(f"Test set Brier Score: {test_brier_score: .4}")

#Inspect individual test probablities
predictions_df = pd.DataFrame(y_prediction_probs, columns=baseline_model.classes_)
predictions_df["actual_outcome"] = y_test.values
print("\nFirst 10 test rows with model probabilities and actual results:")
print(predictions_df.head(10))