#---------------------#
# DO NOT MODIFY BEGIN #
#---------------------#

import logging

import util
from problems.q1c_problem import q1c_problem

#-------------------#
# DO NOT MODIFY END #
#-------------------#

from collections import namedtuple
Node = namedtuple("Node", ["g_cost",  "coordinate", "path"])

class Data:
    def __init__(self,goals, distances, pairDistance):

        self.goals = goals
        self.closesetGoals = distances
        self.distancesPair = pairDistance

    def visited(self, goal):
        self.goals.remove(goal)


def q1c_solver(problem: q1c_problem):
    # YOUR CODE HERE
    start, goals = problem.getStartState()
    d = {coord: breadth_first_search(problem, coord) for coord in goals}
    distances = breadth_first_search(problem,start)

    data = Data(goals, distances, d)

    goal, mainPath = astar(start, problem,data)
    data.visited(goal)

    while data.goals:
        goal, path = astar(goal, problem,data)
        if goal is None:
            break
        data.visited(goal)
        mainPath += path
    return mainPath

def astar(initialState, problem, data):
    closedList = set()
    openList = util.PriorityQueue()
    openList.push(Node(0,initialState,[]),0)
    nodeCost = {initialState:0}
    while not openList.isEmpty():
        g_cost, coordinate, path = openList.pop()
        if coordinate in data.goals:
            return coordinate, path
        for successor, action in problem.getSuccessors(coordinate):
            g_cost = nodeCost[coordinate] +1
            h_cost = astar_heuristic(currentLoc=successor, goals=data.goals)
            # h_cost = astar_heuristicWithDistance(g_cost, data)
            f_cost = g_cost + h_cost
            if successor not in nodeCost or g_cost < nodeCost[successor]:
                nodeCost[successor] = g_cost
                openList.push((g_cost,successor , path + [action]),f_cost)

    return None, None
def astar_heuristic(currentLoc:(int,int), goals:[(int,int)]):
    # return min([util.manhattanDistance(currentLoc, goal) for goal in goals])
    min = float('inf')
    min_goal = None
    for goal in goals:
        distance = util.manhattanDistance(currentLoc,goal)
        if distance < min:
            min = distance
            min_goal = goal
    max = float('-inf')

    for goal in goals:
        if goal == min_goal:
            continue
        distance = util.manhattanDistance(currentLoc, goal)
        if distance > min:
            max = distance
    return min + max

def astar_heuristicWithDistance(currentCost, data: Data):
    if len(data.closesetGoals)>1:
        minDistance, nodeMin = data.closesetGoals.pop(0)
        maxDistance, nodeMax = data.distancesPair[nodeMin].pop(0)
        return minDistance + maxDistance + currentCost
    else:
        return data.closesetGoals[0][0]




def breadth_first_search(problem: q1c_problem, start):
    closedList = set()
    openList = util.Queue()
    openList.push((start,0))
    distanceArray = []
    while not openList.isEmpty():
        node, distance = openList.pop()
        if problem.isGoalState(node):
            distanceArray.append((distance, node))
        if node in closedList:
            continue
        closedList.add(node)
        for successor, action in problem.getSuccessors(node):
            openList.push((successor,distance+1))
    return distanceArray

