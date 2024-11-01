# trainPerceptron.py
# -----------------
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

import sys
import util
from pacman import Directions
from perceptronPacman import PerceptronPacman
from perceptronPacmanMulti import PerceptronPacman as PerceptronPacmanMulti
import samples
import numpy as np
import math
import pandas as pd
from featureExtraction import TRAINING_SET_SIZE, TEST_SET_SIZE

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
def default(str):
    return str + ' [Default: %default]'


USAGE_STRING = """
  USAGE:      python trainPerceptron.py <options>
  EXAMPLES:   (1) python trainPerceptron.py
                  - trains the default mostFrequent classifier on the digit dataset
                  using the default 100 training examples and
                  then test the classifier on test data
              (2) python trainPerceptron.py -c naiveBayes -d digits -t 1000 -f -o -1 3 -2 6 -k 2.5
                  - would run the naive Bayes classifier on 1000 training examples
                  using the enhancedFeatureExtractorDigits function to get the features
                  on the faces dataset, would use the smoothing parameter equals to 2.5, would
                  test the classifier on the test data and performs an odd ratio analysis
                  with label1=3 vs. label2=6
                 """


def readCommand(argv):
    "Processes the command used to run from the command line."
    from optparse import OptionParser
    parser = OptionParser(USAGE_STRING)

    parser.add_option('-t', '--training', help=default('The size of the training set'), default=TRAINING_SET_SIZE, type="int")
    parser.add_option('-i', '--iterations', help=default("Maximum iterations to run training"), default=20, type="int")
    parser.add_option('-l', '--learning_rate', help=default("Learning rate to use in training"), default=1, type="float")
    parser.add_option('-s', '--test', help=default("Amount of test data to use"), default=TEST_SET_SIZE, type="int")
    parser.add_option('-w', '--weights_path', help=default("Where to save your models weights to"), default="./models/q3_weights.model", type="string")
    parser.add_option('-a', '--activation_func', help=default("Activation function to use"), default="sigmoid", type="string")

    options, otherjunk = parser.parse_args(argv)
    if len(otherjunk) != 0: raise Exception('Command line input not understood: ' + str(otherjunk))
    args = {}

    # Set up variables according to the command line input.
    print("Training Perceptron")
    print("--------------------")

    if options.training <= 0:
        print("Training set size should be a positive integer (you provided: %d)" % options.training)
        print(USAGE_STRING)
        sys.exit(2)

    if options.test <= 0:
        print("Testing set size should be a positive integer (you provided: %d)" % options.test)
        print(USAGE_STRING)
        sys.exit(2)

    args['num_iterations'] = options.iterations
    args['training_size'] = options.training
    args['testing_size'] = options.test
    args["learning_rate"] = options.learning_rate
    args['weights_path'] = options.weights_path
    args['activation_func'] = options.activation_func

    print(args)
    print(options)

    return args, options

activaction_func_all = ["sigmoid", "relu", "tanh"]
ALL_features = [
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
most_statistically_significant_features = [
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
most_important_based_on_gameplay=[
    "closestFoodNow",
    "closestGhost",
    "closestGhostNow",
    'eatenByGhost',
    'foodWithinFiveSpaces',
    'foodWithinNineSpaces',
    'foodWithinThreeSpaces',
    'furthestFood',
]

features =[ALL_features, most_statistically_significant_features, most_important_based_on_gameplay]
def runClassifier(args):

    numTraining = args['training_size']
    numTest = args['testing_size']
    num_iterations = args['num_iterations']
    learning_rate = args['learning_rate']
    weight_save_path = args['weights_path']


    df_train = pd.read_csv("./pacmandata/q3_train.csv").head(numTraining)
    df_validation = pd.read_csv("./pacmandata/q3_validation.csv").head(numTest)
    df_test = pd.read_csv("./pacmandata/q3_test.csv").head(numTest)

    print(len(df_train))
    print(len(df_validation))
    print(len(df_test))

    trainingData = df_train.drop(columns=["label"]).to_numpy()
    trainingLabels = df_train["label"]

    validationData = df_validation.drop(columns=["label"]).to_numpy()
    validationLabels = df_validation["label"]

    testData = df_test.drop(columns=["label"]).to_numpy()
    testLabels = df_test["label"]

    batches = [5, 10, 20, 50, 100]
    # for activaction_func in  activaction_func_all:
    #     print(f"Training with activation function: {activaction_func}")

    iterations = [100,1000,10000]

    activaction_func = "tanh"
        # create the model
    # for iter in iterations:

    classifier = PerceptronPacman(num_train_iterations=num_iterations, learning_rate=learning_rate, activation_function=activaction_func, feature_names=ALL_features)

    # Conduct training and testing
    print("Training...")
    weight, log_loss, mse = classifier.train(trainingData, trainingLabels, validationData, validationLabels, batch_split=5)
    plot_evaluation(log_loss, mse)
    y_pred = np.array([1 if classifier.predict(x) >= 0.5 else 0 for x in testData])
    accuracy = accuracy_score(testLabels, y_pred)
    print("Accuracy: ", accuracy)
    print(classification_report(testLabels, y_pred))
    mse_test = np.mean((y_pred - testLabels) ** 2)
    print("MSE: ", mse_test)
    cm = confusion_matrix(testLabels, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot()
    plt.show()
    print(y_pred)
    plot_predict(np.array([classifier.predict(x) for x in testData]), testLabels, f"learning_rate={learning_rate}, num_iterations={num_iterations}, activation_func={activaction_func}")

    print("Testing...")
    test_performance = classifier.evaluate(testData, testLabels)
    print(test_performance)

    # Save the model weights to file
    classifier.save_weights("./models/q3_weights_" + activaction_func +"batch_5"+str(num_iterations)+ "test.model")

    # return classifier

def runClassifierPredict(args):

        numTraining = args['training_size']
        numTest = args['testing_size']
        num_iterations = args['num_iterations']
        learning_rate = args['learning_rate']
        weight_save_path = args['weights_path']

        df_train = pd.read_csv("./pacmandata/q3_train.csv").head(numTraining)
        df_validation = pd.read_csv("./pacmandata/q3_validation.csv").head(numTest)
        df_test = pd.read_csv("./pacmandata/q3_test.csv").head(numTest)

        print(len(df_train))
        print(len(df_validation))
        print(len(df_test))

        trainingData = df_train.drop(columns=["label"]).to_numpy()
        trainingLabels = df_train["label"]

        validationData = df_validation.drop(columns=["label"]).to_numpy()
        validationLabels = df_validation["label"]

        testData = df_test.drop(columns=["label"]).to_numpy()
        testLabels = df_test["label"]

        # create the model
        classifier = PerceptronPacmanMulti(num_train_iterations=num_iterations, learning_rate=learning_rate)
        print("Training...")
        weight, log_loss, mse = classifier.train(trainingData, trainingLabels, validationData, validationLabels)
        plot_evaluation(log_loss, mse)
        # classifier.load_weights(weight_save_path)
        y_pred = np.array([1 if classifier.predict(x) >= 0.5 else 0 for x in testData])
        accuracy = accuracy_score(testLabels, y_pred)
        print("Accuracy: ", accuracy)
        print(classification_report(testLabels, y_pred))
        mse_test = np.mean((y_pred - testLabels) ** 2)
        print("MSE: ", mse_test)
        classifier.save_weights(weight_save_path)

        print("testing save and load")
        temp_classifier = PerceptronPacmanMulti(num_train_iterations=num_iterations, learning_rate=learning_rate)
        temp_classifier.load_weights(weight_save_path)
        y_pred = np.array([1 if temp_classifier.predict(x) >= 0.5 else 0 for x in testData])
        accuracy = accuracy_score(testLabels, y_pred)
        print("Test file Accuracy: ", accuracy)
        print(classification_report(testLabels, y_pred))

def plot_predict(y_pred_proba, y_test, model):
    plt.figure(figsize=(10, 6))
    sns.histplot(y_pred_proba[y_test == 1], color='blue', kde=True, label='Class 1')
    sns.histplot(y_pred_proba[y_test == 0], color='red', kde=True, label='Class 0')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Frequency')
    plt.title(model)
    plt.legend()
    plt.show()


def plot_evaluation(log_loss, mse):
    plt.figure(figsize=(10, 6))
    plt.plot(log_loss, label='Log Loss')
    plt.plot(mse, label='MSE')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.title('Loss vs. Iterations')
    plt.legend()
    plt.show()



if __name__ == '__main__':
    # Read input
    args, options = readCommand(sys.argv[1:])
    # runClassifierPredict(args)
    # Run classifier
    runClassifier(args)