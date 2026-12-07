
#online source: https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html


import torch
from torch import nn
from torch import optim
import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler, LabelEncoder

#Step 1: load the symmetrically doubled dataset from pase 1 to train this model
df = pd.read_csv("Cleaned_rallies.csv")

#Defining inputs and outputs, x takes all the inputs from the data and y give sthe outcomes
input_features = ["set_num", "rally_num", "focal_score", "opp_score", "focal_serving"]
x = df[input_features].values
y_raw = df["outcome"].values

#We need to translate real world daatta into format that pytorchs matematical engine can understand, 
# we start with label encoder (opp_early_net...into integer)
label = LabelEncoder()
y = label.fit_transform(y_raw)
num_classes = len(label.classes_)

#Train/test split and initializing regularized MLR model
#Keeps 80% of badminton rallies for training and holds back 20% unseen rallies for testing.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#Feature scaling using standard scaler to adjust number so all have mean of 0 ans Standard deviatio of 1 because 
#Neural networks model use Gradient descend algorithm which updates weights step by step.
#Scaling puts all features on an equal playing field.
scaler = StandardScaler()
x_trainScaled = scaler.fit_transform(x_train)
x_testScaled = scaler.transform(x_test)

#Convert the data into pytorch tensors bcz it cannot train on pandas or python lists
x_train = torch.FloatTensor(x_trainScaled)
x_test = torch.FloatTensor(x_testScaled)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)


#Creating NNM for our project, took from https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html#define-the-class
class NeuralNetworkforBadminton(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(inputs, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, outputs),
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits
        
num_classes = 6
badminton_model = NeuralNetworkforBadminton(inputs=5, outputs=num_classes)



#Loss function and optimization
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(badminton_model.parameters(), lr=0.01)

#Optimizing model parameter and trainig: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
def train_loop(model, loss_fn, optimizer, epochs=500):
    for epoch  in range(epochs):
        model.train()

        optimizer.zero_grad()  #clear old gradients
        pred = model(x_train)   #forwaed pass
        loss = loss_fn(pred, y_train)  #calculate loss
        # Backpropagation
        loss.backward()   #computes gradients, backward pass
        optimizer.step()   #update weights


        if (epoch +1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

print("Training the PyTorch NNM....")            
train_loop(badminton_model, loss_fn, optimizer, epochs=500)
print("Training has completed\n")


    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True

#Evaluate using loss lose and brier score loss
badminton_model.eval()
with torch.no_grad():
    test_logits = badminton_model(x_test)
    y_prediction_probs = torch.softmax(test_logits, dim=1).numpy() #get predicted probabilities


test_log_loss = log_loss(y_test, y_prediction_probs) #calculate log loss
#For multiclass brier score, 
y_test_dummies = pd.get_dummies(y_test). values
test_brier_score = np.mean(np.sum((y_prediction_probs - y_test_dummies) ** 2, axis=1)) #mean squared error across all clases

print(f"Evaluation Results")
print(f"Test set Log Loss: {test_log_loss: .4}")
print(f"Test set Brier Score: {test_brier_score: .4}")


#Inspect individual test probablities
actual_text_labels = label.inverse_transform(y_test.numpy())
predictions_df = pd.DataFrame(y_prediction_probs, columns=label.classes_)
predictions_df["actual_outcome"] = actual_text_labels
print("\nFirst 10 test rows with model probabilities and actual results:")
print(predictions_df.head(10))


#When presented with some training data, our untrained network is likely not to give the correct answer.
# Loss function measures the degree of dissimilarity of obtained result to the target value, and it is the 
# loss function that we want to minimize during training. To calculate the loss we make a prediction using 
# the inputs of our given data sample and compare it against the true data label value.