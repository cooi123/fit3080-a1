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
    def __init__(self,goals, problem):

        self.visitedGoals ={goal:False for goal in goals}
        self.problem = problem

    def visited(self, goal):
        self.visitedGoals[goal] = True


def q1c_solver(problem: q1c_problem):
    # YOUR CODE HERE
    start, goals = problem.getStartState()

    data = Data(goals, problem)

    goal, mainPath = astar(start, problem,data)
    data.visited(goal)

    while not all(data.visitedGoals.values()):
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
        if not data.visitedGoals.get(coordinate, True):
            return coordinate, path
        for successor, action in problem.getSuccessors(coordinate):
            g_cost = nodeCost[coordinate] +1
            # h_cost = astar_heuristic(currentLoc=successor, data=data)
            # h_cost = astar_heuristicWithDistance(successor, data)
            h_cost = astar_heuristicWithManhattanDistance(successor, data)
            f_cost = g_cost + h_cost
            if successor not in nodeCost or g_cost < nodeCost[successor]:
                nodeCost[successor] = g_cost
                openList.push((g_cost,successor , path + [action]),f_cost)

    return None, []
def astar_heuristic(currentLoc:(int,int), data: Data):
    notVisited = [goal for goal, visited in data.visitedGoals.items() if not visited]
    return min([util.manhattanDistance(currentLoc, goal) for goal in notVisited])

def astar_heuristicWithManhattanDistance(currentLoc, data: Data):
    min_distance = float('inf')
    closest = None
    for goal, visited in data.visitedGoals.items():
        if not visited:
            distance = util.manhattanDistance(currentLoc, goal)
            if distance < min_distance:
                min_distance = distance
                closest = goal

    furtherAfterDistance = max([util.manhattanDistance(closest, goal) for goal in data.visitedGoals if not data.visitedGoals[goal]])

    return min_distance + furtherAfterDistance
def astar_heuristicWithDistance(currentLoc, data: Data):
    closest, closestDistance = breadth_first_search(data, currentLoc)
    further, furtherAfterDistance = breadth_first_search(data, closest, min=False)

    return closestDistance + furtherAfterDistance

def breadth_first_search(data, start, min =True):
    closedList = set()
    openList = util.Queue()
    openList.push((start,0))
    t = []
    while not openList.isEmpty():
        node, distance = openList.pop()
        if node in closedList:
            continue
        t.append((node,distance))
        if min and not data.visitedGoals.get(node, True):
            return node, distance
        closedList.add(node)
        for successor, action in data.problem.getSuccessors(node):
            openList.push((successor,distance+1))
    if not min:
        # t is already sorted by distnace in increasing order
        return t[-1]
