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
    """
    Things to consider:
    1. Food, the closer the better
    2. Ghost, the further the better


    """

    agentNum = currentGameState.getNumAgents()
    ghotsPos = [(int(currentGameState.getGhostPosition(i)[0]),int(currentGameState.getGhostPosition(i)[1])) for i in range(1, agentNum)  if currentGameState.getGhostState(i).scaredTimer == 0]
    score = currentGameState.getScore()
    capsuleList = currentGameState.getCapsules()
    scaredGhostPos = [(int(currentGameState.getGhostPosition(i)[0]),int(currentGameState.getGhostPosition(i)[1])) for i in range(1, agentNum) if currentGameState.getGhostState(i).scaredTimer > 0]
    foods = currentGameState.getFood().asList()
    #find the closest food, the smaller the better
    # closestFood = findFoodBFS(currentGameState)
    closestFood = min([manhattanDistance(currentGameState.getPacmanPosition(), food) for food in currentGameState.getFood().asList()]+[999])
    #distnace of the closest ghost, the bigger the better
    # closestGhost = findClosestObjectBFS(currentGameState, ghotsPos)
    closestGhost = min([manhattanDistance(currentGameState.getPacmanPosition(), ghost) for ghost in ghotsPos] + [9999])

    # closestCapsule = findClosestObjectBFS(currentGameState, capsuleList)
    closestCapsule = min([manhattanDistance(currentGameState.getPacmanPosition(), capsule) for capsule in capsuleList] + [9999])

    # closestScaredGhost = findClosestObjectBFS(currentGameState, scaredGhostPos)
    closestScaredGhost = min([manhattanDistance(currentGameState.getPacmanPosition(), ghost) for ghost in scaredGhostPos] + [9999])
    print(
        f"closestFood: {closestFood}, closestGhost: {closestGhost}, closestCapsule: {closestCapsule}, closestScaredGhost: {closestScaredGhost}")

    FOOD_CONSTANT = 10      # Reward for food
    CAPSULE_CONSTANT = 50   # Reward for capsules
    GHOST_PENALTY = -200    # Penalty for nearby ghosts
    SCARED_GHOST_BONUS = 100  # Bonus for chasing scared ghosts
    GHOST_DANGER_DISTANCE = 2  # Distance threshold for ghost dange
    FOOD_REMAINING_CONSTANT = 5
    # 1. Prioritize chasing the closest scared ghost if a capsule was eaten
    if closestScaredGhost < 9999:
        # If ghosts are scared, prioritize chasing the closest scared ghost
        print("Scared ghost")
        return score + SCARED_GHOST_BONUS - closestScaredGhost

    if closestGhost < GHOST_DANGER_DISTANCE:
        # If a ghost is nearby and a capsule is also close, prioritize the capsule
        if closestCapsule < GHOST_DANGER_DISTANCE:
            print("Capsule")
            return score + CAPSULE_CONSTANT - closestCapsule
        else:
            # If ghost is close and no capsule, apply ghost penalty
            print("Ghost")
            return score + GHOST_PENALTY
    if len(foods) <FOOD_REMAINING_CONSTANT:
        print("Food")
        return score + FOOD_CONSTANT
    if closestGhost >= GHOST_DANGER_DISTANCE:
        print("Food")
        return score + FOOD_CONSTANT - closestFood

    return score

def findFoodBFS(currentGameState):
    pacmanPos = currentGameState.getPacmanPosition()
    closedList = set()
    openList = util.Queue()
    openList.push((pacmanPos, 0))
    while not openList.isEmpty():
        currentPos, distance = openList.pop()

        if currentGameState.hasFood(*currentPos):
            return distance
        closedList.add(currentPos)
        for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x, y = currentPos
            dx, dy = Actions.directionToVector(action)
            nextx, nexty = int(x + dx), int(y + dy)
            if not currentGameState.hasWall(nextx, nexty) and (nextx, nexty) not in closedList:
                openList.push(((nextx, nexty), 1))
    return 9999

def findClosestObjectBFS(currentGameState, objPos):
    pacmanPos = currentGameState.getPacmanPosition()
    print(objPos)
    closedList = set()
    openList = util.Queue()
    openList.push((pacmanPos, 0))
    while not openList.isEmpty():
        currentPos, distance = openList.pop()
        if currentPos in objPos:
            return distance
        closedList.add(currentPos)
        for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x, y = currentPos
            dx, dy = Actions.directionToVector(action)
            nextx, nexty = int(x + dx), int(y + dy)
            if not currentGameState.hasWall(nextx, nexty) and (nextx, nexty) not in closedList:
                openList.push(((nextx, nexty), 1))
    return 9999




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
        n= gameState.getNumAgents()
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




