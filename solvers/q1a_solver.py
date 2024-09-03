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
        #initialised starting position with cost of 0 and empty path
        self.openList.push(Node(0,start,[]),0)
        self.closedList = {start:0}

def astar_initialise(problem: q1a_problem):
    # YOUR CODE HERE
    start,goal = problem.getStartState()
    astarData = AStarData(start,goal)
    return astarData

def astar_loop_body(problem: q1a_problem, astarData: AStarData, verbose =False):
    if astarData.openList.isEmpty():
        return True, []
    #get the node with minimum f_cost
    node = astarData.openList.pop()
    # if reached goal state return True and path to goal
    if problem.isGoalState(node.coordinate):
        return True, node.path
    neighbours =problem.getSuccessors(node.coordinate)
    for coord, action, cost in neighbours:

        g_cost = astarData.closedList[node.coordinate] + cost
        h_cost = astar_heuristic(coord, astarData.goal)
        f_cost = g_cost + h_cost
        #if not explored or more optimal
        if coord not in astarData.closedList or g_cost < astarData.closedList[coord]:
            astarData.closedList[coord] = g_cost
            astarData.openList.push(Node(g_cost,coord, node.path + [action]), f_cost)
    return False, neighbours
def astar_heuristic(current, goal):
    # using Manhattan disctance
    return util.manhattanDistance(current, goal)
    # return euclideanDistance(current, goal)

def euclideanDistance(current, goal):
    return ((current[0]-goal[0])**2 + (current[1]-goal[1])**2)**0.5