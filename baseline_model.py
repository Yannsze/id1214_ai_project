
import pandas as pd
from sklearn.linear_model import LogisticRegression


#Step 1: load the symmetrically doubled dataset from pase 1 to train this model
df = pd.read_csv("Cleaned_rallies.csv")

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


#Make predictions using fully trained model
probabilities = baseline_model.predict_proba(x_train)

#put probablities into clean table with outcomes
predictions_df = pd.DataFrame(probabilities, columns=baseline_model.classes_)
predictions_df["actual_outcome"] = y_train.values
print("\nFirst 10 rows of predicted  probabilities:")
print(predictions_df.head(10))