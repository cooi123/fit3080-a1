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
import numpy as np
from featureExtractors import FEATURE_NAMES

PRINT = True
ALL = [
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


class PerceptronPacman:

    def __init__(self, num_train_iterations=20, learning_rate=1, feature_names=ALL, activation_function="sigmoid"):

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
        feature_names_to_use_prune = [
            "closestFoodNow",
            "closestGhost",
            "closestGhostNow",
            "eatsCapsule",
            "eatsFood",
            "foodWithinFiveSpaces",
            "foodWithinNineSpaces",
            "foodWithinThreeSpaces",
            "furthestFood",
            "numberAvailableActions",
            "ratioCapsuleDistance",
            "ratioFoodDistance",
            "ratioGhostDistance",
            "ratioScaredGhostDistance",

        ]
        
        # we start our indexing from 1 because the bias term is at index 0 in the data set
        feature_name_to_idx = dict(zip(FEATURE_NAMES, np.arange(1, len(FEATURE_NAMES) + 1)))

        # a list of the indices for the features that should be used. We always include 0 for the bias term.
        self.features_to_use = [0] + [feature_name_to_idx[feature_name] for feature_name in feature_names]

        #randomly initialize weights keep bias term at 1
        self.weights = np.random.rand(len(self.features_to_use))

        self.activation_function = activation_function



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

            # Calculate output with bias and weights for a single vector
            output = np.dot(vector_to_classify, self.weights)

        elif feature_vector.ndim == 2:
            # Matrix case (2D array)
            # Check if we need to select specific features
            if feature_vector.shape[1] > len(self.features_to_use):
                vector_to_classify = feature_vector[:, self.features_to_use]
            else:
                vector_to_classify = feature_vector

            # Calculate output with bias for each row in the matrix
            output = np.dot(vector_to_classify, self.weights)
        else:
            raise ValueError("Input feature_vector should be either a 1D or 2D numpy array.")

        # Apply activation function to the output
        return self.activationOutput(output)


    def activationHidden(self, x):
        """
        Implement your chosen activation function for any hidden layers here.
        """

        "*** YOUR CODE HERE ***"
        return self.sigmoid(x)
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
        loss = None
        if self.activation_function == "sigmoid":
            # log loss
            loss = -np.mean(labels * np.log(predictions + 1e-9) + (1 - labels) * np.log(1 - predictions + 1e-9))
        elif self.activation_function == "relu":
            loss = np.mean(np.maximum(0, -labels * predictions + labels - 1 + predictions))
        elif self.activation_function == "tanh":
            loss = np.mean((labels - predictions) ** 2)

        return {"log loss": loss, "mse": mse}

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

        for i in range(self.max_iterations):
            predictions = self.predict(X_train)
            errors =  predictions - trainingLabels
            d_values= None
            if self.activation_function == "sigmoid":

                d_values = self.sigmoid_derivative(predictions)
            elif self.activation_function == "relu":
                d_values = self.relu_derivative(predictions)
            elif self.activation_function == "tanh":
                d_values = self.tanh_derivative(predictions)


            dw = (1/N) * np.dot(X_train.T, errors * d_values)  # Gradient with respect to weights
            db = (1/N) * np.sum(errors * d_values)


            # # sigmoid_derivative = self.sigmoid_derivative(predictions)
            # dw = (2 / N) * np.dot(X_train.T, errors * d_values)  # Gradient with respect to weights
            # db = (2 / N) * np.sum(errors * d_values)  # Gradient with respect to bias

            dw[0]=0
            # Update weights and bias using gradient descent
            self.weights -= self.learning_rate * dw
            self.weights[0] -= self.learning_rate  * db

            train_loss = self.evaluate(trainingData, trainingLabels)
            validation_loss = self.evaluate(validationData, validationLabels)
            if i % 10 == 0:
                print(f"Iteration: {i} Train MSE: {train_loss['mse']} Validation loss: {validation_loss['mse']}")
                print(f"Iteration: {i} Train loss: {train_loss['log loss']} Validation loss: {validation_loss['log loss']}")
            log_loss_history.append(train_loss["log loss"])
            mse_history.append(train_loss["mse"])
            ### check for convergence
            # if abs(previous_loss - validation_loss["log loss"]) < threshold:
            #     print("Converged at iteration: ", i)
            #     break
            # previous_loss = validation_loss["log loss"]
        return self.weights, log_loss_history, mse_history



    def save_weights(self, weights_path):
        """
        Saves your weights to a .model file. You're free to format this however you like.
        For example with a single layer perceptron you could just save a single line with all the weights.
        """
        metadata = f"{{'learning_rate': {self.learning_rate}, 'num_iterations': {self.max_iterations}, 'activation_function': '{self.activation_function}'}}"
        np.savetxt(weights_path, self.weights, header = metadata)

    def load_weights(self, weights_path):
        """
        Loads your weights from a .model file. 
        Whatever you do here should work with the formatting of your save_weights function.
        """
        #get metadata
        with open(weights_path, "r") as f:
            metadata = f.readline().strip()
        metadata = eval(metadata.replace('#', '').strip())
        print(metadata)
        self.learning_rate = metadata["learning_rate"]
        self.max_iterations = metadata["num_iterations"]
        self.activation_function = metadata["activation_function"]
        #load weights
        self.weights = np.loadtxt(weights_path)

