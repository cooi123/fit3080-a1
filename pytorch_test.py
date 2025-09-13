import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import json

class SingleLayerReLUModel(nn.Module):
    def __init__(self, input_size, output_size, task_type="classification"):
        super(SingleLayerReLUModel, self).__init__()
        self.task_type = task_type
        self.fc = nn.Linear(input_size, output_size)  # Single linear layer
        self.relu = nn.ReLU()  # ReLU activation

        # Choose the output activation based on the task type
        if task_type == "classification" and output_size > 1:
            self.output_activation = nn.Softmax(dim=1)
        elif task_type == "classification" and output_size == 1:
            self.output_activation = nn.Sigmoid()
        else:
            self.output_activation = nn.Identity()  # No activation for regression

    def forward(self, x):
        x = self.fc(x)  # Linear transformation
        x = self.relu(x)  # Apply ReLU activation
        return self.output_activation(x)  # Apply output activation (if any)
def get_loss_function(task_type):
    if task_type == "classification":
        if output_size == 1:  # Binary classification
            return nn.BCELoss()
        else:  # Multi-class classification
            return nn.CrossEntropyLoss()
    else:  # Regression
        return nn.MSELoss()


class MultiLayerPerceptron(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, task_type="classification"):
        super(MultiLayerPerceptron, self).__init__()

        # Store task type to determine output activation
        self.task_type = task_type

        # Dynamically create hidden layers
        layers = []
        in_features = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())  # Add ReLU activation after each hidden layer
            in_features = hidden_size

        # Output layer
        layers.append(nn.Linear(in_features, output_size))

        # Choose the output activation based on the task type
        if task_type == "classification" and output_size > 1:
            layers.append(nn.Softmax(dim=1))
        elif task_type == "classification" and output_size == 1:
            layers.append(nn.Sigmoid())
        else:
            layers.append(nn.Identity())  # No activation for regression

        # Define the entire network as a Sequential module
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class MultiLayerPerceptronSigmoid(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, task_type="classification"):
        super(MultiLayerPerceptronSigmoid, self).__init__()

        # Store task type to determine output activation
        self.task_type = task_type
        self.dropout = nn.Dropout(0.3)

        # Dynamically create hidden layers with Sigmoid activation
        layers = []
        in_features = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())  # Use Sigmoid activation after each hidden layer
            in_features = hidden_size

        # Output layer
        layers.append(nn.Linear(in_features, output_size))

        # Choose the output activation based on the task type
        if task_type == "classification" and output_size > 1:
            layers.append(nn.Softmax(dim=1))  # Softmax for multi-class classification
        elif task_type == "classification" and output_size == 1:
            layers.append(nn.Sigmoid())  # Sigmoid for binary classification
        else:
            layers.append(nn.Identity())  # No activation for regression

        # Define the entire network as a Sequential module
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class SingleLayerSigmoidPerceptron(nn.Module):
    def __init__(self, input_size):
        super(SingleLayerSigmoidPerceptron, self).__init__()
        # Single linear layer with sigmoid activation
        self.fc = nn.Linear(input_size, 1)  # Output size is 1 for binary classification
        self.sigmoid = nn.Sigmoid()  # Sigmoid activation

    def forward(self, x):
        x = self.fc(x)  # Linear transformation
        x = self.sigmoid(x)  # Apply Sigmoid activation
        return x

input_size = 20  # Number of features
output_size = 1  # Output size (1 for binary, or >1 for multi-class)
hidden_sizes = [32,16]
task_type = "classification"  # Change to "regression" for regression tasks
learning_rate = 0.01
num_epochs = 10000



df_train = pd.read_csv("./pacmandata/q3_train.csv")
df_validation = pd.read_csv("./pacmandata/q3_validation.csv")
df_test = pd.read_csv("./pacmandata/q3_test.csv")

print(len(df_train))
print(len(df_validation))
print(len(df_test))

trainingData = df_train.drop(columns=["label"]).to_numpy()
# trainingData = trainingData[:, [ 2, 8, 9, 12, 15, 16, 17, 18, 19, 14, 7]]
trainingLabel = df_train["label"].to_numpy()

X_train = torch.from_numpy(trainingData).float()
y_train = torch.from_numpy(trainingLabel).float().view(-1,1)
print(X_train.shape)
print(y_train.shape)

validationData = df_validation.drop(columns=["label"]).to_numpy()
validationLabels = df_validation["label"]

testData = df_test.drop(columns=["label"]).to_numpy()
# testData = testData[:, [ 2, 8, 9, 12, 15, 16, 17, 18, 19, 14, 7]]
testLabels = df_test["label"]

# Initialize model, loss function, and optimizer
# model = SingleLayerReLUModel(input_size, output_size, task_type)
model = MultiLayerPerceptronSigmoid(input_size, hidden_sizes, output_size, task_type)
criterion = get_loss_function(task_type)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

prev_loss = 0
# Training loop
for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if abs(prev_loss - loss.item()) < 1e-5:
        print("Converged at iteration: ", epoch)
        break

    # Print loss every 10 epochs
    if (epoch + 1) % 100 == 0:
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}")

X_test = torch.from_numpy(testData).float()
y_test = torch.from_numpy(testLabels.to_numpy()).float().view(-1,1)

# Inference
model.eval()  # Set to evaluation mode
with torch.no_grad():  # Disable gradient calculation for inference
    test_outputs = model(X_test)
    predictions = (test_outputs>0.5).float()
    correct = (predictions == y_test).sum().item()  # Count correct predictions
    total = y_test.size(0)  # Total number of samples
    accuracy = correct / total

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(predictions)
print("Test Predictions:", test_outputs)

# weights = model.fc.weight.data  # Weight matrix of the linear layer
# bias = model.fc.bias.data
# weights_np = weights.numpy()
# bias_np = bias.numpy()

# np.savetxt("./models/q3_weights_torch.model", weights_np)
# print("Weights (Numpy):", weights_np)
# print("Bias (Numpy):", bias_np)

state_dict = model.state_dict()
layer=1
state_dict_json = {}
for key, value in state_dict.items():
    if 'weight' in key:
        state_dict_json[f'w{layer}'] = value.numpy()
    elif 'bias' in key:
        state_dict_json[f'b{layer}'] = value.numpy()
        layer+=1

# print(state_dict_json)

np.savez("./models/q3_weights_torch.model", **state_dict_json)

# for idx, layer in enumerate(model.model):
#     # Check if the layer is a linear layer
#     if isinstance(layer, nn.Linear):
#         print(f"Layer {idx} - Weights:", layer.weight.data)
#         print(f"Layer {idx} - Bias:", layer.bias.data)
#
# for idx, layer in enumerate(model.model):
#     if isinstance(layer, nn.Linear):
#         np.savetxt(f"layer_{idx}_weights.csv", layer.weight.data.cpu().numpy(), delimiter=",")
#         np.savetxt(f"layer_{idx}_bias.csv", layer.bias.data.cpu().numpy(), delimiter=",")
# print("Layer weights and biases saved to CSV files")