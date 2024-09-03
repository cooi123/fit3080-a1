import logging
import random

import util
from game import Actions, Agent, Directions
from logs.search_logger import log_function
from pacman import GameState
from util import manhattanDistance


def scoreEvaluationFunction(currentGameState):
    """
      This default evaluation function just returns the score of the state.
      The score is the same one displayed in the Pacman GUI.

      This evaluation function is meant for use with adversarial search agents
      (not reflex agents).
    """
    return currentGameState.getScore()
def foodEvaluationFunction(currentGameState):

    foodList = currentGameState.getFood().asList()
    pacmanPos = currentGameState.getPacmanPosition()
    distanceToFood = [manhattanDistance(pacmanPos, food) for food in foodList]
    score = currentGameState.getScore()

    return score + sum(1/distance if distance >0 else 1 for distance in distanceToFood)

class Q2_Agent(Agent):

    def __init__(self, evalFn = 'foodEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)


    @log_function
    def getAction(self, gameState: GameState):
        """
            Returns the minimax action from the current gameState using self.depth
            and self.evaluationFunction.

            Here are some method calls that might be useful when implementing minimax.

            gameState.getLegalActions(agentIndex):
            Returns a list of legal actions for an agent
            agentIndex=0 means Pacman, ghosts are >= 1

            gameState.generateSuccessor(agentIndex, action):
            Returns the successor game state after an agent takes an action

            gameState.getNumAgents():
            Returns the total number of agents in the game
        """
        logger = logging.getLogger('root')
        logger.info('MinimaxAgent')
        ghost= gameState.getGhostPositions()

        return self.minimax(gameState,self.depth, 0)

    def minimax(self, gameState, depth, agentIndex):
        legalActions = gameState.getLegalActions(agentIndex)
        v = float('-inf')
        bestAction = "Stop"
        alpha = float('-inf')
        beta = float('inf')
        optimalActions = []
        for action in legalActions:
            # print(f"alpha: {alpha}, beta: {beta}")
            maxV= self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex+1, alpha, beta)
            optimalActions.append((action, maxV))
            print(f"maxV: {maxV} for action: {action}")
            if maxV > v:
                v = maxV
                bestAction = action
                alpha = max(alpha, v)
            if v >= beta:
                return bestAction
        #tie breaker
        optimalActions = [action for action in optimalActions if action[1] == v]
        # closetFood = self.getClosestFood(gameState.getPacmanPosition(), gameState.getFood().asList())
        #
        # newPos = [gameState.generateSuccessor(agentIndex, action).getPacmanPosition() for action,cost in optimalActions]
        # print(f"newPos: {newPos}, currentPos: {gameState.getPacmanPosition()}, food list: {gameState.getFood().asList()}")
        # distanceToFood = [manhattanDistance(pos, closetFood) for pos in newPos]
        # print(f"distanceToFood: {distanceToFood}")
        # index = distanceToFood.index(min(distanceToFood))
        #
        print(f"value: {v}, action: {bestAction} from optimalActions: {optimalActions}")
        return bestAction

    def max_value(self, gameState, depth, agentIndex, alpha, beta):
        if depth < 0 or gameState.isWin() or gameState.isLose():
            score = self.evaluationFunction(gameState)
            print(f"score: {score} at depth: {depth} for agent: {agentIndex}")
            return score
        v = float('-inf')
        for action in gameState.getLegalActions(agentIndex):
            v2 = self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex + 1, alpha, beta)
            print(f"v2: {v2} at depth: {depth}: for agent: {agentIndex} for action: {action}")
            if v2 > v:
                v = v2
                alpha = max(alpha, v)
            if v >= beta:
                return v
        return v


    def min_value(self, gameState, depth, agentIndex, alpha, beta):
        ghostDistance = gameState.getGhostPosition(agentIndex)
        # if manhattanDistance(ghostDistance, gameState.getPacmanPosition()) > 5:
        #     return self.evaluationFunction(gameState)
        if depth<0 or gameState.isWin() or gameState.isLose():
            score = self.evaluationFunction(gameState)
            print(f"score: {score} at depth: {depth} for agent: {agentIndex}")
            return score
        v = float('inf')
        for action in gameState.getLegalActions(agentIndex):
            if agentIndex == gameState.getNumAgents() - 1:
                v2 = self.max_value(gameState.generateSuccessor(agentIndex, action), depth - 1, 0, alpha, beta)
            else:
                v2 = self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex + 1, alpha, beta)
            print(f"v2: {v2} at depth: {depth} for agent: {agentIndex} for action: {action}")
            if v2 < v:
                v = v2
                beta = min(beta, v)
            if v <= alpha:
                return v

        return v

    def getClosestFood(self, pacManPos, foodList):
        distanceToFood = [(manhattanDistance(pacManPos, food), food) for food in foodList]
        index = distanceToFood.index(min(distanceToFood))
        return distanceToFood[index][1]



