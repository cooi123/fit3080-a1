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
    def __init__(self,goals):
        self.goals = goals
    def visited(self, goal):
        self.goals.remove(goal)

def q1c_solver(problem: q1c_problem):
    # YOUR CODE HERE
    start, goals = problem.getStartState()
    data = Data(goals)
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
    while not openList.isEmpty():
        g_cost, coordinate, path = openList.pop()
        if coordinate in closedList:
            continue
        closedList.add(coordinate)
        if coordinate in data.goals:
            return coordinate, path

        for successor, action in problem.getSuccessors(coordinate):
            g_cost = g_cost + 1
            h_cost = astar_heuristic(successor, data.goals)
            f_cost = g_cost + h_cost
            openList.push((g_cost,successor , path + [action]),f_cost)
    return None, None
def astar_heuristic(state, goals):

    return min([util.manhattanDistance(state, goal) for goal in goals])

def breadth_first_search(problem: q1c_problem, start, threshold=10):
    closedList = set()
    goals = []
    openList = util.Queue()
    openList.push((start,0))
    while not openList.isEmpty():
        node, distance = openList.pop()
        if distance > threshold:
            break
        if node in closedList:
            continue
        closedList.add(node)
        if problem.isGoalState(node):
            goals.append((node,distance))

        for successor, action in problem.getSuccessors(node):
            openList.push((successor,distance+1 ))
    return goals

