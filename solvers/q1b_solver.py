#---------------------#
# DO NOT MODIFY BEGIN #
#---------------------#

import logging

import util
from problems.q1b_problem import q1b_problem

def q1b_solver(problem: q1b_problem):
    astarData = astar_initialise(problem)
    num_expansions = 0
    terminate = False
    while not terminate:
        num_expansions += 1
        terminate, result = astar_loop_body(problem, astarData)
    print(f'Number of node expansions: {num_expansions}')
    return result

#-------------------#
# DO NOT MODIFY END #
#-------------------#

from collections import namedtuple
Node = namedtuple("Node", ["g_cost",  "coordinate", "path"])
class AStarData:
    # YOUR CODE HERE
    def __init__(self, start, goals):
        self.goals = goals
        self.openList = util.PriorityQueue()
        self.openList.push(Node(0,start,[]),0)
        self.closedList = {}
        self.currentGoal = None
        self.added ={}

def astar_initialise(problem: q1b_problem):
    # YOUR CODE HERE
    start,goals = problem.getStartState()
    astarData = AStarData(start,goals)
    return astarData


def astar_loop_body(problem: q1b_problem, astarData: AStarData):
    node = astarData.openList.pop()

    while node.coordinate in astarData.closedList and not astarData.openList.isEmpty():
        node = astarData.openList.pop()
        # if reached goal state return True and path to goal

    astarData.closedList[node.coordinate] = node.g_cost
    neighbours =problem.getSuccessors(node.coordinate)
    for neighbour in neighbours:
        g_cost = node.g_cost + 1
        h_cost, currentGoal = astar_heuristic(neighbour[0], astarData.goals, currentGoal=astarData.currentGoal)
        f_cost = g_cost + h_cost
        astarData.currentGoal = currentGoal
        # print(f"neighbour: {neighbour} g_cost: {g_cost} h_cost: {h_cost} f_cost: {f_cost}, path: {node.path + [neighbour[1]]}")
        if problem.isGoalState(neighbour[0]):
            return True, node.path + [neighbour[1]]
        astarData.openList.push(Node(g_cost, neighbour[0], node.path + [neighbour[1]]), f_cost)
            # astarData.added[neighbour[0]] = f_cost
    return False, node
def astar_heuristic(current, goals, currentGoal):
    # using Manhattan disctance
    min = float('inf')
    for goal in goals:
        distance = util.manhattanDistance(current, goal) if goal ==currentGoal else util.manhattanDistance(current, goal) *1.25
        if distance < min:
            min = distance
            currentGoal = goal

    return min, currentGoal

