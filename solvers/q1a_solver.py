#---------------------#
# DO NOT MODIFY BEGIN #
#---------------------#

import logging

import util
from problems.q1a_problem import q1a_problem

def q1a_solver(problem: q1a_problem):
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
    def __init__(self, start, goal):
        self.goal = goal
        self.openList = util.PriorityQueue()
        self.openList.push(Node(0,start,[]),0)
        self.closedList = {}

def astar_initialise(problem: q1a_problem):
    # YOUR CODE HERE
    start,goal = problem.getStartState()
    astarData = AStarData(start,goal)


    return astarData

def astar_loop_body(problem: q1a_problem, astarData: AStarData):
    node = astarData.openList.pop()
    # if reached goal state return True and path to goal
    if problem.isGoalState(node.coordinate):
        return True, node.path
    # else expand the node and return False
    if astarData.closedList.get(node.coordinate) is not None:
        return False, []
    astarData.closedList[node.coordinate] = node.g_cost
    neighbours =problem.getSuccessors(node.coordinate)

    for neighbour in neighbours:
        g_cost = node.g_cost + 1
        h_cost = astar_heuristic(neighbour[0], astarData.goal)
        f_cost = g_cost + h_cost
        print(f"neighbour: {neighbour} g_cost: {g_cost} h_cost: {h_cost} f_cost: {f_cost}, path: {node.path + [neighbour[1]]}")
        astarData.openList.push(Node(f_cost, neighbour[0], node.path + [neighbour[1]]), f_cost)
    return False, neighbours
def astar_heuristic(current, goal):
    # using Manhattan disctance
    return util.manhattanDistance(current, goal)

