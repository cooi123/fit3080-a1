import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
# Training data
X = np.array([[-0.01, -0.67, -0.79],
              [0.19, -1.09, -0.07],
              [-0.46, -0.60, -0.57],
              [-1.17, -1.34, -0.61],
              [-0.83, -1.63, 0.01],
              [0.59, 0.68, 0.56],
              [0.80, 0.56, 0.94],
              [0.18, -0.26, 0.53],
              [0.19, 0.40, 1.02],
              [0.75, -0.20, 1.13]])

y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # Labels

# Test data points
test_data = np.array([[-0.97, -1.64, -1.06],
                      [1.02, 0.98, 1.57],
                      [1.86, 0.20, 0.71],
                      [0.55, -0.78, -0.39]])

df_train = pd.read_csv("./pacmandata/q3_train.csv")
df_validation = pd.read_csv("./pacmandata/q3_validation.csv")
df_test = pd.read_csv("./pacmandata/q3_test.csv")

print(len(df_train))
print(len(df_validation))
print(len(df_test))

trainingData = df_train.drop(columns=["label"]).to_numpy()
trainingLabels = df_train["label"]

validationData = df_validation.drop(columns=["label"]).to_numpy()
validationLabels = df_validation["label"]

testData = df_test.drop(columns=["label"]).to_numpy()
testLabels = df_test["label"]


# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Mean Squared Error function
def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Logistic regression model with MSE loss and gradient descent
def train(X, y, learning_rate=0.1, iterations=100):
    N, m = X.shape  # N: number of samples, m: number of features
    weights = np.zeros(m)  # Initialize weights
    bias = 0  # Initialize bias
    mse_history = []  # List to store MSE at each iteration

    for i in range(iterations):
        # Linear combination of inputs and weights
        linear_model = np.dot(X, weights) + bias
        # Apply sigmoid to get predictions
        predictions = sigmoid(linear_model)

        # Compute the derivative of the sigmoid function
        sigmoid_derivative = predictions * (1 - predictions)

        # Compute error
        error = predictions - y

        # Compute gradients based on MSE and sigmoid derivative
        dw = (2 / N) * np.dot(X.T, error * sigmoid_derivative)  # Gradient with respect to weights
        db = (2 / N) * np.sum(error * sigmoid_derivative)  # Gradient with respect to bias

        # Update weights and bias using gradient descent
        weights -= learning_rate * dw
        bias -= learning_rate * db

        # Compute Mean Squared Error for monitoring
        mse = mean_squared_error(y, predictions)
        mse_history.append(mse)  # Save MSE for this iteration

        # Optionally print the progress every few iterations
        if i % 10 == 0:
            print(f"Iteration {i}: MSE = {mse}")

    return weights, bias, mse_history

# Prediction function
def predict(X, weights, bias):
    linear_model = np.dot(X, weights) + bias
    predictions = sigmoid(linear_model)
    
    # Convert probabilities to class labels with a threshold of 0.5
    return [1 if p >= 0.5 else 0 for p in predictions]

# Training the model
weights, bias, mse_history = train(trainingData, trainingLabels, learning_rate=0.1, iterations=300)

# Output final estimated weights and MSE after training
print("\nFinal estimated weights:", weights)
print("Final bias:", bias)
print("Final Mean Squared Error:", mse_history[-1])
#log loss
predictions = sigmoid(np.dot(testData, weights) + bias)
loss = -np.mean(testLabels * np.log(predictions + 1e-9) + (1 - testLabels) * np.log(1 - predictions + 1e-9))
print("Log loss: ", loss)

np.savetxt("models/q3_weights.model", weights)

# Predicting class labels for test data points
# predicted_labels = predict(test_data, weights, bias)
#
# print("\nPredicted class labels for the test data points:")
# for i, label in enumerate(predicted_labels, 1):
#     print(f"Data point {i}: Class {label}")

# Plotting the MSE over iterations
plt.plot(mse_history)
plt.title('MSE over iterations')
plt.xlabel('Iteration')
plt.ylabel('Mean Squared Error')
plt.grid(True)
plt.show()
