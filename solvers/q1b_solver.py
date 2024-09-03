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
        self.nodeCost = {start:0}

def astar_initialise(problem: q1b_problem):
    # YOUR CODE HERE
    start,goals = problem.getStartState()
    astarData = AStarData(start,goals)
    return astarData


def astar_loop_body(problem: q1b_problem, astarData: AStarData):
    node = astarData.openList.pop()
    astarData.closedList[node.coordinate] = node.g_cost
    neighbours =problem.getSuccessors(node.coordinate)
    for coord, action, cost in neighbours:
        g_cost = astarData.nodeCost[node.coordinate] + cost
        h_cost, currentGoal = astar_heuristic(coord, astarData.goals, currentGoal=astarData.currentGoal)
        f_cost = g_cost + h_cost
        astarData.currentGoal = currentGoal
        if problem.isGoalState(coord):
            return True, node.path + [action]
        if coord not in astarData.nodeCost or g_cost < astarData.nodeCost[coord]:
            astarData.nodeCost[coord] = g_cost
            astarData.openList.push(Node(g_cost, coord, node.path + [action]), f_cost)
    return False, node
def astar_heuristic(current, goals, currentGoal):
    # using Manhattan disctance
    min = float('inf')
    for goal in goals:
        distance = util.manhattanDistance(current, goal) if goal ==currentGoal else util.manhattanDistance(current, goal) *1.5
        if distance < min:
            min = distance
            currentGoal = goal
    return min, currentGoal


