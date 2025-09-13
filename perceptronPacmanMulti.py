# perceptron_pacman.py
# --------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

import util
from pacman import GameState
import random
import numpy as np
from pacman import Directions
import math
import json
import numpy as np
from featureExtractors import FEATURE_NAMES

PRINT = True


class PerceptronPacman:

    def __init__(self, layer =4, hidden_sizes=[64,32,16], num_train_iterations=20, learning_rate=1):

        self.max_iterations = num_train_iterations
        self.learning_rate = learning_rate

        # A list of which features to include by name. To exclude a feature comment out the line with that feature name
        feature_names_to_use = [
            'closestFood', 
            'closestFoodNow',
            'closestGhost',
            'closestGhostNow',
            'closestScaredGhost',
            'closestScaredGhostNow',
            'eatenByGhost',
            'eatsCapsule',
            'eatsFood',
            "foodCount",
            'foodWithinFiveSpaces',
            'foodWithinNineSpaces',
            'foodWithinThreeSpaces',  
            'furthestFood', 
            'numberAvailableActions',
            "ratioCapsuleDistance",
            "ratioFoodDistance",
            "ratioGhostDistance",
            "ratioScaredGhostDistance"
            ]

        # we start our indexing from 1 because the bias term is at index 0 in the data set
        feature_name_to_idx = dict(zip(FEATURE_NAMES, np.arange(1, len(FEATURE_NAMES) + 1)))

        # a list of the indices for the features that should be used. We always include 0 for the bias term.
        self.features_to_use = [0] + [feature_name_to_idx[feature_name] for feature_name in feature_names_to_use]

        self.layer = layer
        self.hidden_sizes = hidden_sizes
        self.output_size = 1
        self.weights = self.__initialize_weights(hidden_sizes)
        self.activation_function = "sigmoid"
        self.hidden_activation = "tanh"
        self.dropout_rate = 0.5


    def __initialize_weights(self, hidden_sizes):
        weights = {}
        # Input layer to first hidden layer
        weights['w1'] = np.random.randn(hidden_sizes[0], len(self.features_to_use)) * np.sqrt(
            1 / len(self.features_to_use))
        weights['b1'] = np.zeros((1, hidden_sizes[0]))

        # Hidden layers
        for i in range(1, len(hidden_sizes)):
            weights['w' + str(i + 1)] = np.random.randn(hidden_sizes[i], hidden_sizes[i - 1]) * np.sqrt(
                1 / hidden_sizes[i - 1])
            weights['b' + str(i + 1)] = np.zeros((1, hidden_sizes[i]))

        # Last hidden layer to output layer
        weights['w' + str(len(hidden_sizes) + 1)] = np.random.randn(self.output_size, hidden_sizes[-1]) * np.sqrt(
            1 / hidden_sizes[-1])
        weights['b' + str(len(hidden_sizes) + 1)] = np.zeros((1, self.output_size))

        return weights
    def predict(self, feature_vector):
        """
        This function should take a feature vector as a numpy array and pass it through your perceptron and output activation function

        THE FEATURE VECTOR WILL HAVE AN ENTRY FOR BIAS ALREADY AT INDEX 0.
        """
        # filter the data to only include your chosen features. We might not need to do this if we're working with training data that has already been filtered.
        ## check shape, if its whole row

        if feature_vector.ndim == 1:
            # Single vector case (1D array)
            vector_to_classify = feature_vector[self.features_to_use] if len(feature_vector) > len(
                self.features_to_use) else feature_vector

        elif feature_vector.ndim == 2:
            # Matrix case (2D array)
            # Check if we need to select specific features
            if feature_vector.shape[1] > len(self.features_to_use):
                vector_to_classify = feature_vector[:, self.features_to_use]
            else:
                vector_to_classify = feature_vector

        else:
            raise ValueError("Input feature_vector should be either a 1D or 2D numpy array.")

        return self.forward(vector_to_classify)


    def activationHidden(self, x):
        """
        Implement your chosen activation function for any hidden layers here.
        """

        "*** YOUR CODE HERE ***"
        if self.hidden_activation == "sigmoid":
            return self.sigmoid(x)
        elif self.hidden_activation == "relu":
            return self.relu(x)
        elif self.hidden_activation == "tanh":
            return self.tanh(x)

    def activationOutput(self, x):
        """
        Implement your chosen activation function for the output here.
        """
        if self.activation_function == "sigmoid":
            return self.sigmoid(x)
        elif self.activation_function == "relu":
            return self.relu(x)
        elif self.activation_function == "tanh":
            return self.tanh(x)



    def sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x*(1-x)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return np.where(x > 0, 1, 0)

    def tanh(self, x):
        return np.tanh(x)

    def tanh_derivative(self, x):
        return 1 - np.tanh(x) ** 2

    def evaluate(self, data, labels):
        """
        This function should take a data set and corresponding labels and compute the performance of the perceptron.
        You might for example use accuracy for classification, but you can implement whatever performance measure
        you think is suitable. You aren't evaluated what you choose here. 
        This function is just used for you to assess the performance of your training.

        The data should be a 2D numpy array where each row is a feature vector

        THE FEATURE VECTOR WILL HAVE AN ENTRY FOR BIAS ALREADY AT INDEX 0.

        The labels should be a list of 1s and 0s, where the value at index i is the
        corresponding label for the feature vector at index i in the appropriate data set. For example, labels[1]
        is the label for the feature at data[1]
        """

        # filter the data to only include your chosen features
        X_eval = data[:, self.features_to_use]


        # #mse
        predictions = self.predict(X_eval)
        mse = np.mean((labels - predictions) ** 2)

        if self.activation_function == "sigmoid":
            # log loss
            loss = -np.mean( labels * np.log(predictions) + (1 - labels) * np.log(1 - predictions))
        elif self.activation_function == "relu":
            loss = np.mean(np.maximum(0, -labels * predictions + labels - 1 + predictions))
        elif self.activation_function == "tanh":
            loss = np.mean((labels - predictions) ** 2)

        return {"mse": mse, "log loss": loss}

    def get_mini_batches(self, X, y, batch_size):
        """
        This function should take a data set and corresponding labels and return random minibatches
        of the specified size. It should return a list of tuples, where the first element of the tuple is a minibatch
        of feature vectors and the second element is a minibatch of labels.
        """

        # filter the data to only include your chosen features
        X = X[:, self.features_to_use]

        N, m = X.shape
        mini_batches = []
        # Shuffle the data
        shuffled_indices = np.random.permutation(N)
        X = X[shuffled_indices]
        y = y[shuffled_indices]
        for i in range(0, N, batch_size):
            X_mini = X[i:i + batch_size,]
            y_mini = y[i:i + batch_size,]
            mini_batches.append((X_mini, y_mini))

        return mini_batches

    def train(self, trainingData, trainingLabels, validationData, validationLabels):
        """
        This function should take training and validation data sets and train the perceptron

        The training and validation data sets should be 2D numpy arrays where each row is a different feature vector

        THE FEATURE VECTOR WILL HAVE AN ENTRY FOR BIAS ALREADY AT INDEX 0.

        The training and validation labels should be a list of 1s and 0s, where the value at index i is the
        corresponding label for the feature vector at index i in the appropriate data set. For example, trainingLabels[1]
        is the label for the feature at trainingData[1]
        """

        # filter the data to only include your chosen features. Use the validation data however you like.
        X_train = trainingData[:, self.features_to_use]
        X_validate = validationData[:, self.features_to_use]
        N,m = X_train.shape
        threshold = 1e-5
        previous_loss = float('inf')  # Initialize with a very large loss
        mse_history = []  # List to store MSE at each iteration
        log_loss_history = []  # List to store log loss at each iteration
        trainingLabels = trainingLabels.values.reshape(-1, 1)
        print(N)
        for i in range(self.max_iterations):
            for X_mini, y_mini in self.get_mini_batches(X_train, trainingLabels, batch_size=N//11):
                activations, zs = self.forward(X_mini, training=True)
                self.backward(X_mini, y_mini, activations, zs)
            # self.backward(X_train, trainingLabels)

            eval = self.evaluate(X_train, trainingLabels)
            loss = eval["log loss"]
            mse = eval["mse"]
            log_loss_history.append(loss)
            mse_history.append(mse)

            if i %100 == 0:print(f"Iteration {i}: Loss = {loss}, MSE = {mse}")


        return self.weights, log_loss_history, mse_history



    def save_weights(self, weights_path):
        """
        Saves your weights to a .model file. You're free to format this however you like.
        For example with a single layer perceptron you could just save a single line with all the weights.
        """

        json_data = {
            'metadata': {
                'layer': self.layer,
                'hidden_sizes': self.hidden_sizes,
                'activation_function': self.activation_function,
                'hidden_activation': self.hidden_activation,
                'learning_rate': self.learning_rate
            },
            'weights': {key: array.tolist() for key, array in self.weights.items()}
        }
        with open(weights_path, 'w') as file:
            json.dump(json_data, file)


    def load_weights(self, weights_path):
        """
        Loads your weights from a .model file. 
        Whatever you do here should work with the formatting of your save_weights function.
        """


        with open(weights_path, 'r') as file:
            json_data = json.load(file)

            self.layer = json_data['metadata']['layer']
            self.hidden_sizes = json_data['metadata']['hidden_sizes']
            self.activation_function = json_data['metadata']['activation_function']
            self.hidden_activation = json_data['metadata']['hidden_activation']
            self.learning_rate = json_data['metadata']['learning_rate']
            self.weights = {key: np.array(array) for key, array in json_data['weights'].items()}




    def hidden_derivative(self, x):
        if self.hidden_activation == "relu":
            return self.relu_derivative(x)
        elif self.hidden_activation == "sigmoid":
            return self.sigmoid_derivative(x)
        elif self.hidden_activation == "tanh":
            return self.tanh_derivative(x)
    def output_derivative(self, x):
        if self.activation_function == "relu":
            return self.relu_derivative(x)
        elif self.activation_function == "sigmoid":
            return self.sigmoid_derivative(x)
        elif self.activation_function == "tanh":
            return self.tanh_derivative(x)
    def backward(self, X, y, activations, zs):
        # Output layer delta calculation
        deltas = {}
        # Ensure y is reshaped to match activations['a' + str(self.layer)]
        y = y.reshape(-1, 1) if y.ndim == 1 else y
        output_error = activations['a' + str(self.layer)] - y
        deltas['delta' + str(self.layer)] = output_error * self.output_derivative(activations['a' + str(self.layer)])

        # Backpropagate error through hidden layers
        for i in range(self.layer - 1, 0, -1):
            activation_derivative = self.hidden_derivative(zs['z' + str(i)])  # Use ReLU derivative for hidden layers
            deltas['delta' + str(i)] = (
                    np.dot(deltas['delta' + str(i + 1)], self.weights['w' + str(i + 1)]) * activation_derivative
            )

        # Update weights and biases with gradient clipping
        for i in range(1, self.layer + 1):
            delta_w = np.dot(deltas['delta' + str(i)].T, activations['a' + str(i - 1)])
            delta_b = np.sum(deltas['delta' + str(i)], axis=0, keepdims=True)

            # Adjust clip value if needed based on observations
            max_gradient = max(np.max(np.abs(delta_w)), np.max(np.abs(delta_b)))
            clip_value = 1
            if max_gradient > clip_value:
                delta_w = delta_w * clip_value / max_gradient
                delta_b = delta_b * clip_value / max_gradient

            self.weights['w' + str(i)] -= self.learning_rate * delta_w
            self.weights['b' + str(i)] -= self.learning_rate * delta_b

    def forward(self, x, training=False):
        layer_num = len(self.weights) // 2  # Total number of layers
        activations = {'a0': x}
        zs={}

        for i in range(1, layer_num + 1):
            # Calculate linear combination with weights and biases
            z = np.dot(x, self.weights['w' + str(i)].T) + self.weights['b' + str(i)]

            # Apply activation function to all hidden layers but not to the output layer
            if i < layer_num:
                zs['z' + str(i)] = z
                x = self.activationHidden(z)  # Hidden layer activation

                if training:
                    # Apply dropout during training
                    dropout_mask = (np.random.rand(*x.shape) > self.dropout_rate).astype(np.float32)

                    x *= dropout_mask  # Zero out neurons as per dropout mask
                    x /= (1 - self.dropout_rate)  # Scale to maintain expected output
                    activations['a' + str(i)] = x  # Store activations for backpropagation

            else:
                x = self.activationOutput(z)  # Output layer activation for predictions
                activations['a' + str(i)] = x  # Store activations for backpropagation

        if training:
            return activations, zs
        else:
            return x


