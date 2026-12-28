
#online source: https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html

import numpy as np
import pandas as pd 
import torch
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, log_loss
from torch import nn

#Step 1: load the symmetrically doubled dataset from pase 1 to train this model
df = pd.read_csv("Cleaned_rallies.csv")

#Defining inputs and outputs, x takes all the inputs from the data and y give sthe outcomes
input_features = ["set_num", "rally_num", "focal_score", "opp_score", "focal_serving"]
x_train = df[input_features]
y_train_raw = df["outcome"]

#We need to translate real world daatta into format that pytorchs matematical engine can understand, 
# we start with label encoder (opp_early_net...into integer)
label = LabelEncoder()
y_train = label.fit_transform(y_train_raw)


#Feature scaling using standard scaler to adjust number so all have mean of 0 ans Standard deviatio of 1 because 
#Neural networks model use Gradient descend algorithm which updates weights step by step.
#Scaling puts all features on an equal playing field.
scaler = StandardScaler()
x_trainScaled = scaler.fit_transform(x_train)


#Convert the data into pytorch tensors bcz it cannot train on pandas or python lists
x_trainTensor = torch.FloatTensor(x_trainScaled)
y_trainTensor = torch.LongTensor(y_train)

#Similar steps with testing dataset
dfTest = pd.read_csv("Test_rallies.csv")

x_test = dfTest[input_features]
y_test_raw = dfTest["outcome"]

y_test = label.transform(y_test_raw)

x_testScaled = scaler.transform(x_test)

x_testTensor = torch.FloatTensor(x_testScaled)
y_testTensor = torch.LongTensor(y_test)



#Creating NNM for our project, took from https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html#define-the-class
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
        
badminton_model = NeuralNetworkforBadminton(inputs=len(input_features), outputs=len(label.classes_))

#Loss function and optimization
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(badminton_model.parameters(), lr=0.01)

#Optimizing model parameter and trainig: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
def train_loop(model, loss_fn, optimizer, epochs=500):
    for epoch  in range(epochs):
        model.train()
        optimizer.zero_grad()  #clear old gradients
        logits = model(x_trainTensor)
        loss = loss_fn(logits, y_trainTensor)  #calculate loss
        # Backpropagation
        loss.backward()   #computes gradients, backward pass
        optimizer.step()   #update weights

        if epoch % 50 == 0:
            print(f"Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}")


print("Training the PyTorch NNM....")            
train_loop(badminton_model, loss_fn, optimizer, epochs=500)
print("Training has completed\n")

badminton_model.eval()
with torch.no_grad():
    logits = badminton_model(x_testTensor)
    probabilities = torch.softmax(logits, dim=1).numpy() #get predicted probabilities

#put probablities into clean table with outcomes
predictions_df = pd.DataFrame(probabilities, columns=label.classes_)
predictions_df["actual_outcome"] = y_test_raw.values

print("\nFirst 10 test rows with model probabilities and actual results:")
print(predictions_df.head(10))

# Predicted outcome (highest probability)
predictions = probabilities.argmax(axis=1)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

# Log loss
logloss = log_loss(
    y_test,
    probabilities,
    labels=np.arange(len(label.classes_))
)

# Multiclass Brier score
y_test_onehot = np.eye(len(label.classes_))[y_test]

brier = np.mean(
    np.sum((probabilities - y_test_onehot) ** 2, axis=1)
)

# _________Class frequency baseline_____________
#Find share (probability) of each out in training data
class_priors = pd.Series(y_train). value_counts(normalize=True).sort_index().values
#Give every test rally those same training probabilities
baseline_probabilities = np.repeat([class_priors], len(y_test), axis=0)
#Pick the single common class for accuracy
most_common_class = np.argmax(class_priors)
baseline_predictions = np.full(len(y_test), most_common_class)
#Compute 3 matrics 
baseline_accuracy = accuracy_score(y_test, baseline_predictions)
baseline_logloss = log_loss(y_test,baseline_probabilities,labels=np.arange(len(label.classes_)))
baseline_brier = np.mean(np.sum((baseline_probabilities - y_test_onehot) ** 2, axis=1))

#Print all outcomes
print("\nClass Frequency Baseline Results")
print("--------------------")
print(f"Accuracy: {baseline_accuracy:.4f}")
print(f"Log Loss: {baseline_logloss:.4f}")
print(f"Brier Score: {baseline_brier:.4f}")

print("\nANN Test Results")
print("--------------------")
print(f"Accuracy: {accuracy:.4f}")
print(f"Log Loss: {logloss:.4f}")
print(f"Brier Score: {brier:.4f}")

# Save the trained ANN and preprocessing objects
Path("models").mkdir(exist_ok=True)

# 1. Save learned neural network weights
torch.save(
    badminton_model.state_dict(),
    "models/ann_model.pth"
)

# 2. Save the scaler used during training
joblib.dump(scaler, "models/scaler.pkl")

# 3. Save the label encoder used during training
joblib.dump(label, "models/label_encoder.pkl")

# 4. Save feature names and their order
joblib.dump(input_features, "models/input_features.pkl")

print("ANN and preprocessing objects saved!")


