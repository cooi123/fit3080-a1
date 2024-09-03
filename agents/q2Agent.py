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

    agentNum = currentGameState.getNumAgents()
    foodList = currentGameState.getFood().asList()
    pacmanPos = currentGameState.getPacmanPosition()
    ghotsPos = {i: currentGameState.getGhostPosition(i) for i in range(1, agentNum)}
    score = currentGameState.getScore()
    capsuleList = currentGameState.getCapsules()

    distanceToFood = [manhattanDistance(pacmanPos, food) for food in foodList]
    distanceToCapsule = [manhattanDistance(pacmanPos, capsule) for capsule in capsuleList]
    distanceToGhost = [manhattanDistance(pacmanPos, ghost) for ghost in ghotsPos.values()]

    foodScore = sum(1/distance if distance > 0 else 1 for distance in distanceToFood) if distanceToFood else 1

    scaredGhosts = [i for i in range(1, agentNum )if currentGameState.getGhostState(i).scaredTimer > 0]

    distanceToScaredGhosts = [manhattanDistance(pacmanPos, ghotsPos[ghost]) for ghost in scaredGhosts] if scaredGhosts else []
    totalDistanceToGhost = sum(distanceToGhost) if distanceToGhost else 1
    totalDistanceToScaredGhosts = sum(distanceToScaredGhosts) if distanceToScaredGhosts else 1

    if min(distanceToGhost) < 5:
        if distanceToCapsule:
            # Prioritize eating capsules if close and ghosts are nearby
            return score + foodScore + 1 / totalDistanceToGhost + 5 * 1 / totalDistanceToScaredGhosts + 10 * 1 / min(
                distanceToCapsule)

        # Consideration for the end-game: If only a few regular dots are left, prioritize clearing them
    if len(foodList) <= 5:
        return score + 10 * foodScore + 1 / totalDistanceToGhost + 5 * 1 / totalDistanceToScaredGhosts

    return score + foodScore + 1 / totalDistanceToGhost + 5 * 1 / totalDistanceToScaredGhosts


class Q2_Agent(Agent):

    def __init__(self, evalFn = 'foodEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

    def tieBreaker(self, optimalActions, gameState):
        #go for the food
        foodList = gameState.getFood().asList()
        pacmanPos = gameState.getPacmanPosition()
        distanceToFood = [manhattanDistance(pacmanPos, food) for food in foodList]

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
        if len(ghost)> 3:
            self.depth=1
        return self.minimax(gameState,self.depth, 0)

    def minimax(self, gameState, depth, agentIndex,verbose = False):
        legalActions = gameState.getLegalActions(agentIndex)
        v = float('-inf')
        bestAction = "Stop"
        alpha = float('-inf')
        beta = float('inf')
        optimalActions = []
        for action in legalActions:
            # print(f"alpha: {alpha}, beta: {beta}")
            maxV= self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex+1, alpha, beta)
            optimalActions.append(( maxV, action))
            if verbose: print(f"maxV: {maxV} for action: {action}")
            if maxV > v:
                v = maxV
                bestAction = action
                alpha = max(alpha, v)
            if v >= beta:
                return bestAction
        #tie breaker
        optimalActions = [action for action in optimalActions if action[0] == v]
        if len(optimalActions)>1:
            print(f"tie breaker with {optimalActions}")
            bestAction = random.choice(optimalActions)[1]

        print(f"bestAction: {bestAction}")
        return bestAction

    def max_value(self, gameState, depth, agentIndex, alpha, beta, verbose = False):
        if depth < 0 or gameState.isWin() or gameState.isLose():
            score = self.evaluationFunction(gameState)
            if verbose: print(f"score: {score} at depth: {depth} for agent: {agentIndex}")
            return score
        v = float('-inf')
        for action in gameState.getLegalActions(agentIndex):
            v2 = self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex + 1, alpha, beta)
            if verbose: print(f"v2: {v2} at depth: {depth}: for agent: {agentIndex} for action: {action}")
            if v2 > v:
                v = v2
                alpha = max(alpha, v)
            if v >= beta:
                return v
        return v


    def min_value(self, gameState, depth, agentIndex, alpha, beta, verbose = False):
        ghostDistance = gameState.getGhostPosition(agentIndex)
        # if manhattanDistance(ghostDistance, gameState.getPacmanPosition()) > 5:
        #     return self.evaluationFunction(gameState)
        if depth<0 or gameState.isWin() or gameState.isLose():
            score = self.evaluationFunction(gameState)
            if verbose: print(f"score: {score} at depth: {depth} for agent: {agentIndex}")
            return score
        v = float('inf')
        for action in gameState.getLegalActions(agentIndex):
            if agentIndex == gameState.getNumAgents() - 1:
                v2 = self.max_value(gameState.generateSuccessor(agentIndex, action), depth - 1, 0, alpha, beta)
            else:
                v2 = self.min_value(gameState.generateSuccessor(agentIndex, action), depth, agentIndex + 1, alpha, beta)
            if verbose: print(f"v2: {v2} at depth: {depth} for agent: {agentIndex} for action: {action}")
            if v2 < v:
                v = v2
                beta = min(beta, v)
            if v <= alpha:
                return v

        return v



